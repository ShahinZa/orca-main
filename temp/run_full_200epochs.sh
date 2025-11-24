#!/bin/bash

# Full 200-epoch enhanced training for CIFAR-10
# This is the main experiment to achieve 89.74-90.24% accuracy

echo "========================================"
echo "ORCA Enhanced - Full 200 Epoch Training"
echo "========================================"
echo ""
echo "Configuration:"
echo "  Dataset:         CIFAR-10"
echo "  Labeled classes: 5 (50%)"
echo "  Novel classes:   5 (50%)"
echo "  Labeled ratio:   0.5"
echo "  Epochs:          200"
echo "  Batch size:      512"
echo "  Enhancements:    ✓ Enabled (activate at epoch 180)"
echo ""
echo "Expected results:"
echo "  Baseline:        89.24% (already completed)"
echo "  Target:          89.74-90.24% (+0.5-1.0%)"
echo ""
echo "Expected time: ~6-8 hours on Apple Silicon M1/M2"
echo ""
echo "⚠️  WARNING: This will run for several hours!"
echo "   Make sure your computer won't sleep."
echo ""
read -p "Press Enter to start, or Ctrl+C to cancel..."

# Record start time
start_time=$(date +%s)

# Create timestamp for this run
timestamp=$(date +%Y%m%d_%H%M%S)

# Change to parent directory to run (orca_cifar.py expects ./pretrained/ path)
cd ..

# Run training
echo ""
echo "Starting training at $(date)..."
echo ""

python3 orca_cifar.py \
    --dataset cifar10 \
    --labeled-num 5 \
    --labeled-ratio 0.5 \
    --epochs 200 \
    --batch-size 512 \
    --seed 1 \
    --use-enhancements \
    --tau-0 0.95 \
    --tau-alpha 0.1 \
    --tau-T 50 \
    --name enhanced_cifar10_${timestamp} \
    --exp_root ./results \
    2>&1 | tee temp/training_log_${timestamp}.txt

# Calculate elapsed time
end_time=$(date +%s)
elapsed=$((end_time - start_time))
hours=$((elapsed / 3600))
minutes=$(((elapsed % 3600) / 60))
seconds=$((elapsed % 60))

echo ""
echo "========================================"
echo "Training Complete!"
echo "========================================"
echo "Finished at: $(date)"
echo "Time elapsed: ${hours}h ${minutes}m ${seconds}s"
echo ""
echo "Results saved to: ./results/enhanced_cifar10_${timestamp}/"
echo "Training log:     ./temp/training_log_${timestamp}.txt"
echo ""
echo "View results:"
echo "  tensorboard --logdir ./results/enhanced_cifar10_${timestamp} --port 6006"
echo ""
echo "Compare with baseline:"
echo "  python3 /Users/shahinzanbaghi/Downloads/extract_baseline_results.py"
echo ""
echo "Next steps:"
echo "  1. Check TensorBoard for final accuracy"
echo "  2. Compare with baseline (89.24%)"
echo "  3. Verify improvement (+0.5-1.0%)"
echo ""
