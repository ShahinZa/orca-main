import torch
import torch.nn as nn
import numpy as np
from scipy.optimize import linear_sum_assignment
import os
import os.path
import torch.nn.functional as F
import math

class TransformTwice:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, inp):
        out1 = self.transform(inp)
        out2 = self.transform(inp)
        return out1, out2

class AverageMeter(object):
    
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)

def accuracy(output, target):
    
    num_correct = np.sum(output == target)
    res = num_correct / len(target)

    return res

def cluster_acc(y_pred, y_true):
    """
    Calculate clustering accuracy. Require scikit-learn installed
    # Arguments
        y: true labels, numpy.array with shape `(n_samples,)`
        y_pred: predicted labels, numpy.array with shape `(n_samples,)`
    # Return
        accuracy, in [0,1]
    """
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(w.max() - w)

    return w[row_ind, col_ind].sum() / y_pred.size

def entropy(x):
    """ 
    Helper function to compute the entropy over the batch 
    input: batch w/ shape [b, num_classes]
    output: entropy value [is ideally -log(num_classes)]
    """
    EPS = 1e-8
    x_ =  torch.clamp(x, min = EPS)
    b =  x_ * torch.log(x_)

    if len(b.size()) == 2: # Sample-wise entropy
        return - b.sum(dim = 1).mean()
    elif len(b.size()) == 1: # Distribution-wise entropy
        return - b.sum()
    else:
        raise ValueError('Input tensor is %d-Dimensional' %(len(b.size())))

class MarginLoss(nn.Module):

    def __init__(self, m=0.2, weight=None, s=10):
        super(MarginLoss, self).__init__()
        self.m = m
        self.s = s
        self.weight = weight

    def forward(self, x, target):
        index = torch.zeros_like(x, dtype=torch.bool)
        index.scatter_(1, target.data.view(-1, 1), 1)
        x_m = x - self.m * self.s

        output = torch.where(index, x_m, x)
        return F.cross_entropy(output, target, weight=self.weight)

def dynamic_threshold(epoch, tau_0=0.95, alpha=0.1, T=50):
    """
    Dynamic threshold adjustment for pseudo-labeling.
    Starts high (selective) and decreases over time (more inclusive).

    Args:
        epoch: Current training epoch
        tau_0: Initial threshold (default: 0.95, high = selective)
        alpha: Adjustment range (default: 0.1, how much to decrease)
        T: Decay constant (default: 50, controls decay speed)

    Returns:
        Adjusted threshold value
        - Epoch 0: tau = 0.95 (high, selective, only very confident samples)
        - Epoch 50: tau ≈ 0.887 (moderate)
        - Epoch 200: tau ≈ 0.852 (lower, more inclusive)
    """
    # Corrected formula: starts at tau_0, decays to (tau_0 - alpha)
    tau_min = tau_0 - alpha  # Minimum threshold (e.g., 0.85)
    return tau_min + alpha * math.exp(-epoch / T)

class TemperatureScaling(nn.Module):
    """
    Temperature scaling for model calibration.
    Can be either learned or fixed.
    """
    def __init__(self, init_temp=1.0, fixed=False):
        super(TemperatureScaling, self).__init__()
        self.fixed = fixed
        if fixed:
            # Fixed temperature (not a parameter, won't be learned)
            self.register_buffer('temperature', torch.ones(1) * init_temp)
        else:
            # Learnable temperature
            self.temperature = nn.Parameter(torch.ones(1) * init_temp)

    def forward(self, logits):
        """
        Apply temperature scaling to logits.

        Args:
            logits: Model output logits

        Returns:
            Temperature-scaled probabilities
        """
        return F.softmax(logits / self.temperature, dim=1)

    def get_temperature(self):
        return self.temperature.item()

class ClassBalancedSampler(torch.utils.data.Sampler):
    """
    Sampler that implements class-balanced sampling based on pseudo-labels.
    Samples are weighted inversely proportional to their class frequency.
    """
    def __init__(self, pseudo_labels, num_samples=None):
        """
        Args:
            pseudo_labels: Array of pseudo-labels for all samples
            num_samples: Number of samples to draw per epoch (default: len(pseudo_labels))
        """
        self.pseudo_labels = np.array(pseudo_labels)
        self.num_samples = num_samples if num_samples is not None else len(pseudo_labels)

        # Calculate class frequencies
        unique_labels, label_counts = np.unique(self.pseudo_labels, return_counts=True)
        self.class_counts = dict(zip(unique_labels, label_counts))

        # Calculate sampling weights (inverse of class frequency)
        self.weights = np.zeros(len(self.pseudo_labels))
        for idx, label in enumerate(self.pseudo_labels):
            self.weights[idx] = 1.0 / self.class_counts[label]

        # Normalize weights
        self.weights = self.weights / self.weights.sum()

    def __iter__(self):
        # Sample indices according to weights
        indices = np.random.choice(
            len(self.pseudo_labels),
            size=self.num_samples,
            replace=True,
            p=self.weights
        )
        return iter(indices.tolist())

    def __len__(self):
        return self.num_samples

def expected_calibration_error(confidences, predictions, labels, num_bins=15):
    """
    Calculate Expected Calibration Error (ECE).

    Args:
        confidences: Confidence scores for predictions
        predictions: Predicted labels
        labels: True labels
        num_bins: Number of bins for calibration (default: 15)

    Returns:
        ECE value
    """
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = np.logical_and(confidences > bin_lower, confidences <= bin_upper)
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            accuracy_in_bin = (predictions[in_bin] == labels[in_bin]).mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return ece