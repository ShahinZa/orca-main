#!/usr/bin/env python3
"""
Compare enhanced 20-epoch test with baseline's first 20 epochs.
This shows if enhancements are effective before running full 200 epochs.
"""

import sys
import numpy as np
from tensorboard.backend.event_processing import event_accumulator

def load_first_n_epochs(logdir, n_epochs=20):
    """Load first N epochs from TensorBoard logs."""
    try:
        ea = event_accumulator.EventAccumulator(logdir)
        ea.Reload()

        # Get metrics
        overall = ea.Scalars('acc/overall')
        seen = ea.Scalars('acc/seen')
        unseen = ea.Scalars('acc/unseen')

        # Take only first n_epochs
        overall_vals = [overall[i].value * 100 for i in range(min(n_epochs, len(overall)))]
        seen_vals = [seen[i].value * 100 for i in range(min(n_epochs, len(seen)))]
        unseen_vals = [unseen[i].value * 100 for i in range(min(n_epochs, len(unseen)))]

        return {
            'overall': overall_vals,
            'seen': seen_vals,
            'unseen': unseen_vals,
            'epochs': len(overall_vals)
        }
    except Exception as e:
        print(f"Error loading {logdir}: {e}")
        return None

def print_comparison(baseline, enhanced):
    """Print detailed comparison."""

    print("=" * 80)
    print("20-EPOCH COMPARISON: Enhanced vs Baseline")
    print("=" * 80)
    print()

    # Check if we have data
    if not baseline or not enhanced:
        print("❌ Error: Missing data")
        if not baseline:
            print("   Baseline not found")
        if not enhanced:
            print("   Enhanced results not found")
        return

    # Check epochs
    print(f"Baseline epochs: {baseline['epochs']}")
    print(f"Enhanced epochs: {enhanced['epochs']}")
    print()

    if baseline['epochs'] < 20 or enhanced['epochs'] < 20:
        print("⚠️  WARNING: Need at least 20 epochs for comparison")
        print()

    # Final epoch comparison (epoch 19, 0-indexed)
    print("FINAL EPOCH (Epoch 19):")
    print("-" * 80)

    baseline_overall = baseline['overall'][-1]
    enhanced_overall = enhanced['overall'][-1]
    baseline_seen = baseline['seen'][-1]
    enhanced_seen = enhanced['seen'][-1]
    baseline_unseen = baseline['unseen'][-1]
    enhanced_unseen = enhanced['unseen'][-1]

    print(f"  Overall Accuracy:")
    print(f"    Baseline:  {baseline_overall:.2f}%")
    print(f"    Enhanced:  {enhanced_overall:.2f}%")
    print(f"    Difference: {enhanced_overall - baseline_overall:+.2f}%")
    print()

    print(f"  Seen Accuracy:")
    print(f"    Baseline:  {baseline_seen:.2f}%")
    print(f"    Enhanced:  {enhanced_seen:.2f}%")
    print(f"    Difference: {enhanced_seen - baseline_seen:+.2f}%")
    print()

    print(f"  Unseen (Novel) Accuracy:")
    print(f"    Baseline:  {baseline_unseen:.2f}%")
    print(f"    Enhanced:  {enhanced_unseen:.2f}%")
    print(f"    Difference: {enhanced_unseen - baseline_unseen:+.2f}%")
    print()

    # Last 5 epochs statistics (epochs 15-19)
    print("LAST 5 EPOCHS (15-19) STATISTICS:")
    print("-" * 80)

    baseline_last5 = baseline['overall'][-5:]
    enhanced_last5 = enhanced['overall'][-5:]

    print(f"  Overall Accuracy:")
    print(f"    Baseline:  {np.mean(baseline_last5):.2f}% ± {np.std(baseline_last5):.3f}%")
    print(f"    Enhanced:  {np.mean(enhanced_last5):.2f}% ± {np.std(enhanced_last5):.3f}%")
    print(f"    Improvement: {np.mean(enhanced_last5) - np.mean(baseline_last5):+.2f}%")
    print()

    # Enhancement activation analysis (epoch 18 = 90% of 20)
    print("ENHANCEMENT ACTIVATION (Epoch 18):")
    print("-" * 80)

    if len(baseline['overall']) >= 19 and len(enhanced['overall']) >= 19:
        baseline_ep17 = baseline['overall'][17]  # Before enhancement (epoch 17)
        baseline_ep18 = baseline['overall'][18]  # Would-be activation (epoch 18)
        enhanced_ep17 = enhanced['overall'][17]  # Before activation
        enhanced_ep18 = enhanced['overall'][18]  # After activation

        baseline_change = baseline_ep18 - baseline_ep17
        enhanced_change = enhanced_ep18 - enhanced_ep17

        print(f"  Baseline (no enhancements):")
        print(f"    Epoch 17: {baseline_ep17:.2f}%")
        print(f"    Epoch 18: {baseline_ep18:.2f}%")
        print(f"    Change:   {baseline_change:+.2f}%")
        print()

        print(f"  Enhanced (enhancements activate at epoch 18):")
        print(f"    Epoch 17: {enhanced_ep17:.2f}%")
        print(f"    Epoch 18: {enhanced_ep18:.2f}%")
        print(f"    Change:   {enhanced_change:+.2f}%")
        print()

        print(f"  Enhancement Impact: {enhanced_change - baseline_change:+.2f}%")
        print()

    # Decision
    print("=" * 80)
    print("DECISION:")
    print("=" * 80)

    improvement = enhanced_overall - baseline_overall

    if improvement >= 0.3:
        print("✅ PROCEED WITH FULL 200 EPOCHS")
        print(f"   Enhancement shows promising improvement (+{improvement:.2f}%)")
        print("   Expected at 200 epochs: +0.5-1.0% over baseline")
        print()
        print("   Next step:")
        print("   bash run_full_200epochs.sh")
    elif improvement >= 0:
        print("⚠️  MARGINAL IMPROVEMENT")
        print(f"   Enhancement shows small improvement (+{improvement:.2f}%)")
        print("   May still be effective over 200 epochs due to cumulative effect")
        print()
        print("   Recommendation: Proceed with caution or adjust enhancements")
    else:
        print("❌ NO IMPROVEMENT")
        print(f"   Enhancement underperforms baseline ({improvement:.2f}%)")
        print("   Review enhancements before full training")
        print()
        print("   Possible issues:")
        print("   - Enhancements too aggressive")
        print("   - Need more epochs to show effect")
        print("   - Configuration error")

    print("=" * 80)

def main():
    print()
    print("Loading baseline (first 20 epochs)...")
    baseline = load_first_n_epochs(
        '/Users/shahinzanbaghi/Downloads/orca-baseline/results/baseline_cifar10',
        n_epochs=20
    )

    print("Loading enhanced (20-epoch test)...")
    enhanced = load_first_n_epochs(
        './results/test_enhanced_20epochs',
        n_epochs=20
    )

    print()
    print_comparison(baseline, enhanced)
    print()

if __name__ == '__main__':
    main()
