#!/bin/bash

# Quick 20-epoch test for CIFAR-10 with enhancements
# Use this to verify everything works before running full 200 epochs

echo "========================================"
echo "ORCA Enhanced - 20 Epoch Test"
echo "========================================"
echo ""
echo "This will run a quick 20-epoch test to:"
echo "  - Verify enhancements activate at epoch 18 (90% of 20)"
echo "  - Check for any errors or crashes"
echo "  - Estimate time per epoch"
echo ""
echo "Expected time: ~30-45 minutes"
echo ""
read -p "Press Enter to start..."

# Record start time
start_time=$(date +%s)

# Change to parent directory to run (orca_cifar.py expects ./pretrained/ path)
cd ..

# Run training
python3 orca_cifar.py \
    --dataset cifar10 \
    --labeled-num 5 \
    --labeled-ratio 0.5 \
    --epochs 20 \
    --batch-size 512 \
    --seed 1 \
    --use-enhancements \
    --tau-0 0.95 \
    --tau-alpha 0.1 \
    --tau-T 50 \
    --name test_enhanced_20epochs \
    --exp_root ./results

# Return to temp directory
cd temp

# Calculate elapsed time
end_time=$(date +%s)
elapsed=$((end_time - start_time))
minutes=$((elapsed / 60))
seconds=$((elapsed % 60))

echo ""
echo "========================================"
echo "Test Complete!"
echo "========================================"
echo "Time elapsed: ${minutes}m ${seconds}s"
echo "Time per epoch: ~$((elapsed / 20))s"
echo ""
echo "Results saved to: ./results/test_enhanced_20epochs/"
echo ""
echo ""
echo "========================================"
echo "Comparing with Baseline..."
echo "========================================"
echo ""

# Run comparison script (we're already in parent dir, so use temp/compare_20epochs.py)
python3 temp/compare_20epochs.py

echo ""
echo "========================================"
echo "Next Steps:"
echo "========================================"
echo ""
echo "1. Review comparison above"
echo "2. View detailed results in TensorBoard:"
echo "     tensorboard --logdir ./results/test_enhanced_20epochs --port 6006"
echo ""
echo "3. If enhancement is effective (✅), run full training:"
echo "     cd temp && bash run_full_200epochs.sh"
echo ""
