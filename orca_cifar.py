import argparse
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import models
import open_world_cifar as datasets
from utils import cluster_acc, AverageMeter, entropy, MarginLoss, accuracy, TransformTwice, \
    dynamic_threshold, expected_calibration_error
from enhancements import EnhancementManager
from sklearn import metrics
import numpy as np
import os
from torch.utils.tensorboard import SummaryWriter
from itertools import cycle


def train(args, model, device, train_label_loader, train_unlabel_loader, optimizer, m, epoch, tf_writer,
          enhancement_manager=None, temp_scaler=None, energy_detector=None):
    model.train()
    if temp_scaler is not None:
        temp_scaler.train()
    bce = nn.BCELoss()
    m = min(m, 0.5)
    ce = MarginLoss(m=-1*m)
    unlabel_loader_iter = cycle(train_unlabel_loader)
    bce_losses = AverageMeter('bce_loss', ':.4e')
    ce_losses = AverageMeter('ce_loss', ':.4e')
    entropy_losses = AverageMeter('entropy_loss', ':.4e')

    # Dynamic threshold for this epoch
    tau = dynamic_threshold(epoch, tau_0=args.tau_0, alpha=args.tau_alpha, T=args.tau_T)

    for batch_idx, ((x, x2), target) in enumerate(train_label_loader):
        
        ((ux, ux2), _) = next(unlabel_loader_iter)

        x = torch.cat([x, ux], 0)
        x2 = torch.cat([x2, ux2], 0)
        labeled_len = len(target)

        x, x2, target = x.to(device), x2.to(device), target.to(device)
        optimizer.zero_grad()
        output, feat = model(x)
        output2, feat2 = model(x2)

        # Apply temperature scaling if available
        if temp_scaler is not None:
            prob = temp_scaler(output)
            prob2 = temp_scaler(output2)
        else:
            prob = F.softmax(output, dim=1)
            prob2 = F.softmax(output2, dim=1)
        
        feat_detach = feat.detach()
        feat_norm = feat_detach / torch.norm(feat_detach, 2, 1, keepdim=True)
        cosine_dist = torch.mm(feat_norm, feat_norm.t())
        labeled_len = len(target)

        pos_pairs = []
        target_np = target.cpu().numpy()
        
        # label part
        for i in range(labeled_len):
            target_i = target_np[i]
            idxs = np.where(target_np == target_i)[0]
            if len(idxs) == 1:
                pos_pairs.append(idxs[0])
            else:
                selec_idx = np.random.choice(idxs, 1)
                while selec_idx == i:
                    selec_idx = np.random.choice(idxs, 1)
                pos_pairs.append(int(selec_idx[0]))

        # unlabel part
        unlabel_cosine_dist = cosine_dist[labeled_len:, :]
        vals, pos_idx = torch.topk(unlabel_cosine_dist, 2, dim=1)
        pos_idx = pos_idx[:, 1].cpu().numpy().flatten().tolist()
        pos_pairs.extend(pos_idx)

        pos_prob = prob2[pos_pairs, :]
        pos_sim = torch.bmm(prob.view(args.batch_size, 1, -1), pos_prob.view(args.batch_size, -1, 1)).squeeze()
        ones = torch.ones_like(pos_sim)

        # Apply confidence weighting if enhancement manager is active
        if enhancement_manager and enhancement_manager.confidence_weighting.is_active:
            # Get confidence scores for unlabeled samples
            unlabel_conf, _ = prob[labeled_len:].max(1)
            # Compute ultra-minimal weights (0.98-1.02)
            unlabel_weights = enhancement_manager.confidence_weighting.compute_weights(unlabel_conf, device)
            # Combine: labeled get weight=1.0, unlabeled get confidence-based weight
            sample_weights = torch.cat([torch.ones(labeled_len, device=device), unlabel_weights])
            # Apply weights to BCE loss (weight the loss, not the inputs!)
            bce_loss_per_sample = F.binary_cross_entropy(pos_sim, ones, reduction='none')
            weighted_loss = bce_loss_per_sample * sample_weights
            bce_loss = weighted_loss.mean()
        else:
            # Before enhancement activation: EXACTLY like baseline (no weighting)
            bce_loss = bce(pos_sim, ones)
        ce_loss = ce(output[:labeled_len], target)
        entropy_loss = entropy(torch.mean(prob, 0))
        
        loss = - entropy_loss + ce_loss + bce_loss

        bce_losses.update(bce_loss.item(), args.batch_size)
        ce_losses.update(ce_loss.item(), args.batch_size)
        entropy_losses.update(entropy_loss.item(), args.batch_size)

        # Update model parameters
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Log training metrics
    tf_writer.add_scalar('loss/bce', bce_losses.avg, epoch)
    tf_writer.add_scalar('loss/ce', ce_losses.avg, epoch)
    tf_writer.add_scalar('loss/entropy', entropy_losses.avg, epoch)
    tf_writer.add_scalar('threshold/tau', tau, epoch)

    # Log enhancement metrics if active
    if temp_scaler is not None:
        tf_writer.add_scalar('temperature/value', temp_scaler.temperature.item(), epoch)
    if energy_detector and energy_detector.is_active:
        tf_writer.add_scalar('energy/mean', energy_detector.energy_stats['mean'], epoch)
        tf_writer.add_scalar('energy/min', energy_detector.energy_stats['min'], epoch)
        tf_writer.add_scalar('energy/max', energy_detector.energy_stats['max'], epoch)


def test(args, model, labeled_num, device, test_loader, epoch, tf_writer, temp_scaler=None, energy_detector=None):
    model.eval()
    if temp_scaler is not None:
        temp_scaler.eval()
    preds = np.array([])
    targets = np.array([])
    confs = np.array([])
    energies = np.array([])
    with torch.no_grad():
        for batch_idx, (x, label) in enumerate(test_loader):
            x, label = x.to(device), label.to(device)
            output, _ = model(x)
            if temp_scaler is not None:
                prob = temp_scaler(output)
            else:
                prob = F.softmax(output, dim=1)
            conf, pred = prob.max(1)
            targets = np.append(targets, label.cpu().numpy())
            preds = np.append(preds, pred.cpu().numpy())
            confs = np.append(confs, conf.cpu().numpy())

            # Compute energy scores if detector is active
            if energy_detector and energy_detector.is_active:
                energy = energy_detector.compute_energy(output)
                energies = np.append(energies, energy.cpu().numpy())
    targets = targets.astype(int)
    preds = preds.astype(int)

    seen_mask = targets < labeled_num
    unseen_mask = ~seen_mask
    overall_acc = cluster_acc(preds, targets)
    seen_acc = accuracy(preds[seen_mask], targets[seen_mask])
    unseen_acc = cluster_acc(preds[unseen_mask], targets[unseen_mask])
    unseen_nmi = metrics.normalized_mutual_info_score(targets[unseen_mask], preds[unseen_mask])
    mean_uncert = 1 - np.mean(confs)

    # Calculate ECE for calibration monitoring
    ece = expected_calibration_error(confs, preds, targets)

    print('Test overall acc {:.4f}, seen acc {:.4f}, unseen acc {:.4f}, ECE {:.4f}'.format(
        overall_acc, seen_acc, unseen_acc, ece))
    tf_writer.add_scalar('acc/overall', overall_acc, epoch)
    tf_writer.add_scalar('acc/seen', seen_acc, epoch)
    tf_writer.add_scalar('acc/unseen', unseen_acc, epoch)
    tf_writer.add_scalar('nmi/unseen', unseen_nmi, epoch)
    tf_writer.add_scalar('uncert/test', mean_uncert, epoch)
    tf_writer.add_scalar('calibration/ece', ece, epoch)

    # Log energy statistics if available
    if energy_detector and energy_detector.is_active and len(energies) > 0:
        tf_writer.add_scalar('energy/test_mean', np.mean(energies), epoch)
        # Separate energy for seen vs unseen classes
        seen_energy = energies[seen_mask]
        unseen_energy = energies[unseen_mask]
        tf_writer.add_scalar('energy/seen_mean', np.mean(seen_energy), epoch)
        tf_writer.add_scalar('energy/unseen_mean', np.mean(unseen_energy), epoch)

    return mean_uncert


def get_pseudo_labels(model, unlabel_loader, device, temp_scaler=None):
    """
    Generate pseudo-labels for unlabeled data.
    Returns array of predicted class labels.
    """
    model.eval()
    if temp_scaler is not None:
        temp_scaler.eval()

    pseudo_labels = []
    with torch.no_grad():
        for batch_idx, ((x, _), _) in enumerate(unlabel_loader):
            x = x.to(device)
            output, _ = model(x)
            if temp_scaler is not None:
                prob = temp_scaler(output)
            else:
                prob = F.softmax(output, dim=1)
            _, pred = prob.max(1)
            pseudo_labels.extend(pred.cpu().numpy().tolist())

    return np.array(pseudo_labels)


def main():
    parser = argparse.ArgumentParser(description='orca')
    parser.add_argument('--milestones', nargs='+', type=int, default=[140, 180])
    parser.add_argument('--dataset', default='cifar100', help='dataset setting')
    parser.add_argument('--labeled-num', default=50, type=int)
    parser.add_argument('--labeled-ratio', default=0.5, type=float)
    parser.add_argument('--seed', type=int, default=1, metavar='S', help='random seed (default: 1)')
    parser.add_argument('--name', type=str, default='debug')
    parser.add_argument('--exp_root', type=str, default='./results/')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('-b', '--batch-size', default=512, type=int,
                    metavar='N',
                    help='mini-batch size')
    parser.add_argument('--use-enhancements', action='store_true',
                    help='Enable all 4 enhancements in last 10%% of training')
    parser.add_argument('--tau-0', default=0.95, type=float,
                    help='Initial confidence threshold')
    parser.add_argument('--tau-alpha', default=0.1, type=float,
                    help='Threshold adjustment range')
    parser.add_argument('--tau-T', default=50, type=int,
                    help='Threshold decay constant')
    args = parser.parse_args()

    # Check for GPU: CUDA (NVIDIA) or MPS (Apple Silicon)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA GPU")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple Silicon GPU (MPS)")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    args.cuda = torch.cuda.is_available()

    args.savedir = os.path.join(args.exp_root, args.name)
    if not os.path.exists(args.savedir):
        os.makedirs(args.savedir)

    if args.dataset == 'cifar10':
        train_label_set = datasets.OPENWORLDCIFAR10(root='./datasets', labeled=True, labeled_num=args.labeled_num, labeled_ratio=args.labeled_ratio, download=True, transform=TransformTwice(datasets.dict_transform['cifar_train']))
        train_unlabel_set = datasets.OPENWORLDCIFAR10(root='./datasets', labeled=False, labeled_num=args.labeled_num, labeled_ratio=args.labeled_ratio, download=True, transform=TransformTwice(datasets.dict_transform['cifar_train']), unlabeled_idxs=train_label_set.unlabeled_idxs)
        test_set = datasets.OPENWORLDCIFAR10(root='./datasets', labeled=False, labeled_num=args.labeled_num, labeled_ratio=args.labeled_ratio, download=True, transform=datasets.dict_transform['cifar_test'], unlabeled_idxs=train_label_set.unlabeled_idxs)
        num_classes = 10
    elif args.dataset == 'cifar100':
        train_label_set = datasets.OPENWORLDCIFAR100(root='./datasets', labeled=True, labeled_num=args.labeled_num, labeled_ratio=args.labeled_ratio, download=True, transform=TransformTwice(datasets.dict_transform['cifar_train']))
        train_unlabel_set = datasets.OPENWORLDCIFAR100(root='./datasets', labeled=False, labeled_num=args.labeled_num, labeled_ratio=args.labeled_ratio, download=True, transform=TransformTwice(datasets.dict_transform['cifar_train']), unlabeled_idxs=train_label_set.unlabeled_idxs)
        test_set = datasets.OPENWORLDCIFAR100(root='./datasets', labeled=False, labeled_num=args.labeled_num, labeled_ratio=args.labeled_ratio, download=True, transform=datasets.dict_transform['cifar_test'], unlabeled_idxs=train_label_set.unlabeled_idxs)
        num_classes = 100
    else:
        warnings.warn('Dataset is not listed')
        return

    labeled_len = len(train_label_set)
    unlabeled_len = len(train_unlabel_set)
    labeled_batch_size = int(args.batch_size * labeled_len / (labeled_len + unlabeled_len))

    # Initialize the splits
    train_label_loader = torch.utils.data.DataLoader(train_label_set, batch_size=labeled_batch_size, shuffle=True, num_workers=2, drop_last=True)
    train_unlabel_loader = torch.utils.data.DataLoader(train_unlabel_set, batch_size=args.batch_size - labeled_batch_size, shuffle=True, num_workers=2, drop_last=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=100, shuffle=False, num_workers=1)

    # First network intialization: pretrain the RotNet network
    model = models.resnet18(num_classes=num_classes)
    model = model.to(device)
    if args.dataset == 'cifar10':
        state_dict = torch.load('./pretrained/simclr_cifar_10.pth.tar')
    elif args.dataset == 'cifar100':
        state_dict = torch.load('./pretrained/simclr_cifar_100.pth.tar')
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)

    # Freeze the earlier filters
    for name, param in model.named_parameters():
        if 'linear' not in name and 'layer4' not in name:
            param.requires_grad = False

    # Initialize EnhancementManager if enhancements are enabled
    enhancement_manager = None
    temp_scaler = None
    energy_detector = None
    if args.use_enhancements:
        enhancement_manager = EnhancementManager(total_epochs=args.epochs, activation_percentage=0.9)
    else:
        print("=" * 80)
        print("RUNNING BASELINE (NO ENHANCEMENTS)")
        print("=" * 80)

    # Set the optimizer
    optimizer = optim.SGD(model.parameters(), lr=1e-1, weight_decay=5e-4, momentum=0.9)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=0.1)

    tf_writer = SummaryWriter(log_dir=args.savedir)

    for epoch in range(args.epochs):
        mean_uncert = test(args, model, args.labeled_num, device, test_loader, epoch, tf_writer, temp_scaler, energy_detector)

        # Check and activate enhancements
        if enhancement_manager:
            activated = enhancement_manager.check_and_activate(
                epoch,
                model=model,
                unlabel_loader=train_unlabel_loader,
                device=device
            )

            # Update temp_scaler if it was activated
            if 'temperature_scaling' in activated:
                temp_scaler = activated['temperature_scaling']

            # Update energy_detector if it was activated
            if 'energy_detection' in activated:
                energy_detector = enhancement_manager.energy_detection

            # Update unlabel_loader if class balancing was activated
            if 'class_balancing' in activated:
                balanced_sampler = activated['class_balancing']
                # Create a BatchSampler to properly batch the custom sampler
                batch_sampler = torch.utils.data.BatchSampler(
                    balanced_sampler,
                    batch_size=args.batch_size - labeled_batch_size,
                    drop_last=True
                )
                train_unlabel_loader = torch.utils.data.DataLoader(
                    train_unlabel_set,
                    batch_sampler=batch_sampler,
                    num_workers=2
                )

        train(args, model, device, train_label_loader, train_unlabel_loader, optimizer, mean_uncert, epoch, tf_writer,
              enhancement_manager, temp_scaler, energy_detector)
        scheduler.step()

    # Final test after last epoch completes
    final_epoch = args.epochs
    test(args, model, args.labeled_num, device, test_loader, final_epoch, tf_writer, temp_scaler, energy_detector)


if __name__ == '__main__':
    main()
