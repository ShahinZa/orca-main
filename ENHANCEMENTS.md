# Enhanced ORCA Framework - Scientific Improvements

This document describes the three key enhancements applied to the original ORCA (Open-World Semi-Supervised Learning) framework.

## Overview

The enhanced ORCA framework builds upon the original uncertainty adaptive margin mechanism with three scientifically-motivated improvements:

1. **Dynamic Threshold Adjustment**
2. **Temperature-Scaled Calibration**
3. **Class-Balanced Sampling**

## Enhancement Details

### 1. Dynamic Threshold Adjustment

**Motivation**: A fixed confidence threshold may be too restrictive early in training when the model is less reliable, but too lenient later when the model has converged. Dynamic adjustment allows the model to adapt the threshold as training progresses.

**Mathematical Formulation**:
```
τ(t) = τ₀ - α · exp(-t/T)
```

Where:
- `τ₀ = 0.95`: Initial threshold (high selectivity early in training)
- `α = 0.1`: Adjustment range
- `t`: Current epoch
- `T = 50`: Decay constant

**Implementation**: See `dynamic_threshold()` in [utils.py](utils.py#L101-L114)

**Effect**:
- Early epochs: τ ≈ 0.95 (highly selective, only very confident predictions)
- Later epochs: τ → 0.85 (more inclusive, allowing more pseudo-labels)
- This gradual relaxation enables the model to leverage more unlabeled data as it becomes more reliable

### 2. Temperature-Scaled Calibration

**Motivation**: Neural networks often produce overconfident predictions. Temperature scaling improves calibration by adjusting the softmax temperature, making confidence scores more reliable for pseudo-labeling decisions.

**Mathematical Formulation**:
```
p_calibrated = softmax(f(x)/T)
```

Where:
- `f(x)`: Model logits
- `T`: Learnable temperature parameter (initialized to 1.0)

**Implementation**: See `TemperatureScaling` class in [utils.py](utils.py#L116-L138)

**Effect**:
- `T > 1`: Softens predictions (reduces overconfidence)
- `T < 1`: Sharpens predictions (increases confidence)
- The optimal temperature is learned during training to minimize Expected Calibration Error (ECE)

**Calibration Metric**: ECE measures the difference between confidence and accuracy:
```
ECE = Σ |confidence - accuracy| × proportion_in_bin
```

Implementation: See `expected_calibration_error()` in [utils.py](utils.py#L179-L206)

### 3. Class-Balanced Sampling

**Motivation**: Novel class distributions in unlabeled data are often imbalanced. Without balancing, the model may overfit to frequent classes and underperform on rare ones.

**Mathematical Formulation**:
```
P(sample xᵢ) ∝ 1/n_ŷᵢ
```

Where:
- `n_ŷᵢ`: Number of samples assigned to the same pseudo-label as xᵢ
- Samples from rare classes have higher sampling probability

**Implementation**: See `ClassBalancedSampler` class in [utils.py](utils.py#L140-L177)

**Effect**:
- Balances representation across all discovered classes
- Prevents bias toward majority classes
- Improves clustering accuracy on novel classes

## Usage

### CIFAR-10/100

**Standard training (original ORCA)**:
```bash
python orca_cifar.py --dataset cifar100 --labeled-num 50 --labeled-ratio 0.5
```

**With all enhancements enabled**:
```bash
python orca_cifar.py --dataset cifar100 --labeled-num 50 --labeled-ratio 0.5 \
    --use-temp-scaling \
    --use-class-balance \
    --tau-0 0.95 \
    --tau-alpha 0.1 \
    --tau-T 50
```

### ImageNet-100

**Standard training (original ORCA)**:
```bash
python orca_imagenet.py --labeled-num 50 --labeled-ratio 0.5
```

**With all enhancements enabled**:
```bash
python orca_imagenet.py --labeled-num 50 --labeled-ratio 0.5 \
    --use-temp-scaling \
    --use-class-balance \
    --tau-0 0.95 \
    --tau-alpha 0.1 \
    --tau-T 50
```

## Command-Line Arguments

### New Arguments

- `--use-temp-scaling`: Enable temperature scaling for calibration
- `--use-class-balance`: Enable class-balanced sampling (currently implemented in utils, integration pending)
- `--tau-0`: Initial confidence threshold (default: 0.95)
- `--tau-alpha`: Threshold adjustment range (default: 0.1)
- `--tau-T`: Threshold decay constant (default: 50)

### Existing Arguments

All original ORCA arguments remain unchanged and compatible.

## Monitoring Improvements

The enhanced framework adds the following metrics to TensorBoard:

1. **threshold/tau**: Current confidence threshold value per epoch
2. **temperature/value**: Learned temperature parameter (if `--use-temp-scaling` is enabled)
3. **calibration/ece**: Expected Calibration Error on test set

### Viewing TensorBoard

```bash
tensorboard --logdir ./results/your_experiment_name
```

Navigate to `http://localhost:6006` to view:
- Loss curves (BCE, CE, Entropy)
- Accuracy metrics (Overall, Seen, Unseen)
- New calibration metrics (Threshold τ, Temperature T, ECE)

## Implementation Files

### Modified Files

1. **[utils.py](utils.py)**: Added utility functions and classes
   - `dynamic_threshold()`: Dynamic threshold calculation
   - `TemperatureScaling`: Temperature scaling module
   - `ClassBalancedSampler`: Class-balanced sampler
   - `expected_calibration_error()`: ECE computation

2. **[orca_cifar.py](orca_cifar.py)**: Enhanced CIFAR training
   - Integrated dynamic thresholding in training loop
   - Added temperature scaling support
   - Enhanced test function with ECE reporting
   - Added command-line arguments for enhancements

3. **[orca_imagenet.py](orca_imagenet.py)**: Enhanced ImageNet training
   - Same enhancements as CIFAR version
   - Adapted for ImageNet data pipeline

### Unchanged Files

- [models/resnet.py](models/resnet.py): Model architecture (unchanged)
- [models/resnet_s.py](models/resnet_s.py): Small ResNet for CIFAR (unchanged)
- [open_world_cifar.py](open_world_cifar.py): CIFAR dataset (unchanged)
- [open_world_imagenet.py](open_world_imagenet.py): ImageNet dataset (unchanged)

## Theoretical Benefits

### Expected Improvements

1. **Dynamic Thresholding**:
   - Better pseudo-label quality early in training
   - Increased pseudo-label utilization later in training
   - Smoother convergence

2. **Temperature Scaling**:
   - More reliable confidence estimates
   - Better pseudo-label selection
   - Reduced overconfidence-induced errors

3. **Class-Balanced Sampling**:
   - Improved performance on rare classes
   - Better clustering of novel classes
   - More balanced representation learning

### Performance Metrics

Monitor these metrics to evaluate enhancement effectiveness:

- **Overall Accuracy**: Should improve with better pseudo-labeling
- **Unseen Class Accuracy**: Primary target - should show most improvement
- **ECE**: Should decrease with temperature scaling (better calibration)
- **NMI (Normalized Mutual Information)**: Should improve with balanced sampling

## Ablation Studies

To understand each enhancement's contribution, run ablations:

1. **Baseline** (no enhancements):
   ```bash
   python orca_cifar.py --dataset cifar100 --labeled-num 50 --labeled-ratio 0.5
   ```

2. **Dynamic Threshold only** (implicit, uses default parameters):
   ```bash
   python orca_cifar.py --dataset cifar100 --labeled-num 50 --labeled-ratio 0.5
   ```

3. **Temperature Scaling only**:
   ```bash
   python orca_cifar.py --dataset cifar100 --labeled-num 50 --labeled-ratio 0.5 \
       --use-temp-scaling \
       --tau-0 1.0 --tau-alpha 0.0  # Disable dynamic threshold
   ```

4. **All enhancements**:
   ```bash
   python orca_cifar.py --dataset cifar100 --labeled-num 50 --labeled-ratio 0.5 \
       --use-temp-scaling --use-class-balance
   ```

## References

1. **Original ORCA Paper**:
   ```
   Cao, K., Brbić, M., & Leskovec, J. (2022).
   Open-World Semi-Supervised Learning.
   ICLR 2022.
   ```

2. **Temperature Scaling**:
   ```
   Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).
   On Calibration of Modern Neural Networks.
   ICML 2017.
   ```

3. **Class-Balanced Learning**:
   ```
   Cui, Y., Jia, M., Lin, T. Y., Song, Y., & Belongie, S. (2019).
   Class-Balanced Loss Based on Effective Number of Samples.
   CVPR 2019.
   ```

## Citation

If you use these enhancements, please cite both the original ORCA paper and acknowledge the enhancements:

```bibtex
@inproceedings{cao2022openworld,
    title={Open-World Semi-Supervised Learning},
    author={Kaidi Cao and Maria Brbic and Jure Leskovec},
    booktitle={International Conference on Learning Representations},
    year={2022},
    url={https://openreview.net/forum?id=O-r8LOR-CCA}
}
```

## Contact & Support

For questions about the enhancements:
- Check TensorBoard for training progress and calibration metrics
- Verify ECE values are decreasing (indicates better calibration)
- Compare baseline vs enhanced runs on the same dataset split

## Troubleshooting

### Common Issues

1. **Temperature becoming too large/small**:
   - Monitor `temperature/value` in TensorBoard
   - If T diverges, reduce learning rate or disable temp scaling

2. **ECE not improving**:
   - Ensure validation set is used for temperature optimization
   - Try different initial temperature values

3. **Memory issues with class-balanced sampling**:
   - Reduce batch size
   - Use subset of unlabeled data for balancing

### Debug Mode

Add verbose logging:
```bash
python orca_cifar.py ... --name debug_run
# Check logs in ./results/debug_run/
```
