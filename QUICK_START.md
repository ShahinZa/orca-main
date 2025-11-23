# Enhanced ORCA - Quick Start Guide

## Installation

1. Install dependencies (same as original ORCA):
```bash
pip install torch==1.9 scikit-learn==1.0.1 tensorboard
```

2. Download pretrained weights:
- CIFAR-10: `./pretrained/simclr_cifar_10.pth.tar`
- CIFAR-100: `./pretrained/simclr_cifar_100.pth.tar`
- ImageNet-100: `./pretrained/simclr_imagenet_100.pth.tar`

Download from: [Google Drive Link](https://drive.google.com/file/d/19tvqJYjqyo9rktr3ULTp_E33IqqPew0D/view?usp=sharing)

---

## Running Enhanced ORCA

### CIFAR-100 with All Enhancements

```bash
python3 orca_cifar.py \
    --dataset cifar100 \
    --labeled-num 50 \
    --labeled-ratio 0.5 \
    --use-temp-scaling \
    --epochs 200 \
    --batch-size 512 \
    --name enhanced_orca_cifar100
```

### CIFAR-10 with All Enhancements

```bash
python3 orca_cifar.py \
    --dataset cifar10 \
    --labeled-num 5 \
    --labeled-ratio 0.5 \
    --use-temp-scaling \
    --epochs 200 \
    --batch-size 512 \
    --name enhanced_orca_cifar10
```

### ImageNet-100 with All Enhancements

First, generate dataset splits:
```bash
python3 data/gen_imagenet_list.py
```

Then run training:
```bash
python3 orca_imagenet.py \
    --dataset-root /path/to/imagenet \
    --labeled-num 50 \
    --labeled-ratio 0.5 \
    --use-temp-scaling \
    --epochs 90 \
    --batch-size 512 \
    --name enhanced_orca_imagenet100
```

---

## Enhancement Flags

### Temperature Scaling (Recommended)
```bash
--use-temp-scaling
```
Enables learnable temperature parameter for better calibration.

### Dynamic Threshold (Always Active)
Control via these parameters:
```bash
--tau-0 0.95          # Initial threshold (default)
--tau-alpha 0.1       # Decay range (default)
--tau-T 50            # Decay constant (default)
```

### Class-Balanced Sampling (Ready for Use)
```bash
--use-class-balance
```
Enables balanced sampling based on pseudo-label distribution.

---

## Monitoring Progress

### Start TensorBoard
```bash
tensorboard --logdir ./results
```
Navigate to: http://localhost:6006

### Key Metrics to Watch

1. **Accuracy Metrics**
   - `acc/overall` - Overall accuracy
   - `acc/seen` - Accuracy on known classes
   - `acc/unseen` - Accuracy on novel classes (main target)

2. **Calibration Metrics** (New)
   - `calibration/ece` - Should decrease over time
   - `temperature/value` - Should stabilize (typically 1-3)
   - `threshold/tau` - Should decay from 0.95 to ~0.85

3. **Loss Metrics**
   - `loss/ce` - Cross-entropy loss
   - `loss/bce` - Binary cross-entropy loss
   - `loss/entropy` - Entropy loss

---

## Output Interpretation

### During Training
```
Test overall acc 0.7234, seen acc 0.8901, unseen acc 0.5123, ECE 0.0432
```

- **overall acc**: Performance across all classes
- **seen acc**: Accuracy on labeled classes (should be high, ~0.85-0.95)
- **unseen acc**: Accuracy on novel classes (main metric to improve)
- **ECE**: Calibration error (lower is better, <0.05 is excellent)

### What Good Results Look Like

**Without Temperature Scaling:**
```
Epoch 50: overall acc 0.68, seen acc 0.87, unseen acc 0.45, ECE 0.12
Epoch 100: overall acc 0.71, seen acc 0.89, unseen acc 0.48, ECE 0.11
```

**With Temperature Scaling:**
```
Epoch 50: overall acc 0.70, seen acc 0.88, unseen acc 0.47, ECE 0.06
Epoch 100: overall acc 0.73, seen acc 0.90, unseen acc 0.51, ECE 0.04
Temperature: 1.8 → 2.1 → 2.3 (converging)
```

---

## Troubleshooting

### Issue: Temperature diverging (T > 10 or T < 0.1)
**Solution:** Reduce learning rate or disable temperature scaling
```bash
--lr 0.01  # Instead of default 0.1
```

### Issue: ECE not decreasing
**Solution:**
1. Ensure sufficient training epochs
2. Check if validation set is properly configured
3. Try different initial temperature
```bash
# Edit utils.py line 121: init_temp=2.0 instead of 1.0
```

### Issue: Low unseen accuracy
**Solution:**
1. Enable class-balanced sampling: `--use-class-balance`
2. Adjust dynamic threshold parameters:
```bash
--tau-0 0.90  # Lower initial threshold
--tau-alpha 0.15  # Larger decay range
```

### Issue: CUDA out of memory
**Solution:** Reduce batch size
```bash
--batch-size 256  # or 128
```

---

## Comparison with Baseline

### Running Baseline (Original ORCA)
Simply omit the enhancement flags:
```bash
python3 orca_cifar.py \
    --dataset cifar100 \
    --labeled-num 50 \
    --labeled-ratio 0.5 \
    --name baseline_orca
```

### Running Enhanced Version
```bash
python3 orca_cifar.py \
    --dataset cifar100 \
    --labeled-num 50 \
    --labeled-ratio 0.5 \
    --use-temp-scaling \
    --name enhanced_orca
```

### Compare in TensorBoard
```bash
tensorboard --logdir ./results
```
Both runs will appear in the same dashboard for easy comparison.

---

## Expected Runtime

| Dataset | Hardware | Time per Epoch | Total Time (200 epochs) |
|---------|----------|----------------|------------------------|
| CIFAR-10 | 1x V100 | ~30s | ~1.5 hours |
| CIFAR-100 | 1x V100 | ~45s | ~2.5 hours |
| ImageNet-100 | 4x V100 | ~15 min | ~22 hours (90 epochs) |

**Note:** CPU training is possible but 10-50x slower.

---

## Best Practices

### 1. Always Use Temperature Scaling
Recommended for all experiments:
```bash
--use-temp-scaling
```

### 2. Monitor ECE Early
If ECE is high (>0.15) after 20 epochs, consider:
- Increasing temperature learning rate
- Using a validation set for temperature optimization

### 3. Adjust Thresholds for Your Dataset
For easier datasets (higher accuracy):
```bash
--tau-0 0.90 --tau-alpha 0.05
```

For harder datasets (lower accuracy):
```bash
--tau-0 0.95 --tau-alpha 0.15
```

### 4. Use Multiple Seeds
```bash
for seed in 1 2 3 4 5; do
    python3 orca_cifar.py ... --seed $seed --name run_seed_${seed}
done
```

---

## Minimal Example

**Simplest command to get started:**
```bash
python3 orca_cifar.py \
    --dataset cifar100 \
    --labeled-num 50 \
    --labeled-ratio 0.5 \
    --use-temp-scaling \
    --name my_first_run
```

Then check results:
```bash
tensorboard --logdir ./results/my_first_run
```

---

## Getting Help

1. **Check Documentation:**
   - [ENHANCEMENTS.md](ENHANCEMENTS.md) - Detailed theory and implementation
   - [CHANGELOG.md](CHANGELOG.md) - What changed from original ORCA
   - [README.md](README.md) - Original ORCA documentation

2. **Debug Mode:**
   Run with `--name debug` and check `./results/debug/` logs

3. **Common Issues:**
   - Ensure pretrained weights are downloaded
   - Check CUDA is available: `python3 -c "import torch; print(torch.cuda.is_available())"`
   - Verify dataset paths are correct

---

## Next Steps

1. ✅ Run baseline ORCA
2. ✅ Run enhanced ORCA with `--use-temp-scaling`
3. ✅ Compare results in TensorBoard
4. ✅ Experiment with threshold parameters
5. ✅ Try class-balanced sampling
6. ✅ Report results and improvements

---

## Success Criteria

Your enhanced ORCA is working well if:

✅ ECE decreases during training (target: <0.05)
✅ Temperature stabilizes (typical range: 1.5-3.0)
✅ Unseen accuracy improves over baseline (+2-5%)
✅ Training converges smoothly
✅ No divergence or instability

Enjoy your enhanced ORCA framework! 🚀
