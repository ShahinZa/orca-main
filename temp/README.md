# Temporary Scripts for ORCA Enhanced Training

This folder contains quick-run scripts for testing and full training.

## Files

### 1. test_20epochs.sh
Quick 20-epoch test to verify enhancements are effective before full training.

**Usage:**
```bash
cd /Users/shahinzanbaghi/Downloads/orca-main/temp
bash test_20epochs.sh
```

**What it does:**
- Runs 20 epochs with all enhancements
- Enhancements activate at epoch 18 (90% of 20)
- Takes ~30-45 minutes
- **Automatically compares with baseline's first 20 epochs**
- Shows if enhancements improve performance

**Output:**
- Results: `../results/test_enhanced_20epochs/`
- Comparison report (printed at end)
- TensorBoard logs included

### 2. run_full_200epochs.sh
Full 200-epoch enhanced training for final results.

**Usage:**
```bash
cd /Users/shahinzanbaghi/Downloads/orca-main/temp
bash run_full_200epochs.sh
```

**What it does:**
- Runs 200 epochs with all enhancements
- Enhancements activate at epoch 180 (90% of 200)
- Takes ~6-8 hours on Apple Silicon M1/M2
- Creates timestamped output folder
- Saves full training log

**Output:**
- Results: `../results/enhanced_cifar10_YYYYMMDD_HHMMSS/`
- Training log: `training_log_YYYYMMDD_HHMMSS.txt`

### 3. compare_20epochs.py
Comparison script (automatically run by test_20epochs.sh).

**Manual Usage:**
```bash
cd /Users/shahinzanbaghi/Downloads/orca-main/temp
python3 compare_20epochs.py
```

**What it does:**
- Loads baseline's first 20 epochs
- Loads enhanced 20-epoch test results
- Compares final epoch (19)
- Analyzes last 5 epochs (15-19)
- Shows enhancement activation impact (epoch 18)
- Provides clear decision: proceed or adjust

## Quick Start

### Step 1: Run Test (Recommended)
```bash
cd /Users/shahinzanbaghi/Downloads/orca-main/temp
bash test_20epochs.sh
```

**Note:** The script automatically changes to the parent directory to run training (since `orca_cifar.py` expects `./pretrained/` path).

Wait ~30-45 minutes. The script will:
- Run 20 epochs
- Automatically compare with baseline
- Show clear decision (✅ proceed or ⚠️ adjust)

### Step 2: Review Comparison Report
The script automatically prints:
```
20-EPOCH COMPARISON: Enhanced vs Baseline
==========================================
FINAL EPOCH (Epoch 19):
  Overall Accuracy:
    Baseline:  XX.XX%
    Enhanced:  XX.XX%
    Difference: +X.XX%

DECISION:
✅ PROCEED WITH FULL 200 EPOCHS
   Enhancement shows promising improvement (+X.XX%)
```

```bash
cd /Users/shahinzanbaghi/Downloads/orca-main
tensorboard --logdir ./results/test_enhanced_20epochs --port 6006
```
Open: http://localhost:6006

### Step 4: Run Full Training
If test passed successfully:
```bash
cd /Users/shahinzanbaghi/Downloads/orca-main/temp
bash run_full_200epochs.sh
```

**Important:** Make sure your computer won't sleep for 6-8 hours!

### Step 4: Compare with Baseline
After training completes:
```bash
python3 /Users/shahinzanbaghi/Downloads/extract_baseline_results.py
```

Then check your enhanced results in TensorBoard.

## Expected Results

### Test (20 epochs)
- Epoch 18: All 4 enhancements activate
- Final accuracy: ~60-70% (not converged yet)
- Purpose: Verify system works

### Full Training (200 epochs)
- Epoch 180: All 4 enhancements activate
- Final accuracy: 89.74-90.24%
- Improvement: +0.5-1.0% over baseline (89.24%)

## Troubleshooting

### Script won't run
```bash
chmod +x test_20epochs.sh run_full_200epochs.sh
```

### Computer sleeps during training
```bash
# macOS: Prevent sleep
caffeinate -i bash run_full_200epochs.sh
```

### Check if training is running
```bash
ps aux | grep orca_cifar.py
```

### Monitor progress in real-time
```bash
# In another terminal while training
cd /Users/shahinzanbaghi/Downloads/orca-main
tensorboard --logdir ./results/enhanced_cifar10_* --port 6006
```

## Cleanup

After successful full training, you can delete test results:
```bash
cd /Users/shahinzanbaghi/Downloads/orca-main
rm -rf ./results/test_enhanced_20epochs
```

This temp folder and all .md files can be deleted once you're done.

---

**Ready to start!**
1. Test: `cd temp && bash test_20epochs.sh` (~45 min)
2. Full: `cd temp && bash run_full_200epochs.sh` (~7 hours)
