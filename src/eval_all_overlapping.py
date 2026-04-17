"""
Batch re-evaluation: run all checkpoints on PlantDoc test split
with overlapping-only (21-class) AND all (27-class) evaluation.

Also runs per-class analysis on the best model.

Usage:
    python src/eval_all_overlapping.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from evaluate import evaluate_checkpoint

CHECKPOINT_DIR = Path(__file__).parent.parent / "checkpoints"

# All checkpoints to evaluate
CHECKPOINTS = [
    # Baselines
    "mobilenetv3_small_best.pth",
    "ghostnet_best.pth",
    "shufflenetv2_best.pth",
    # SimAM variants
    "shufflenetv2_simam_best.pth",
    "shufflenetv2_simam_randaug_best.pth",
    "shufflenetv2_simam_cutmix_best.pth",
    "shufflenetv2_simam_randaug_cutmix_best.pth",
    "shufflenetv2_simam_bgswap_best.pth",
    # MMD variants
    "shufflenetv2_simam_mmd_best.pth",
    "shufflenetv2_simam_randaug_cutmix_mmd_best.pth",
    "shufflenetv2_simam_mmd_transductive_best.pth",
]


def main():
    results_summary = []

    for ckpt_name in CHECKPOINTS:
        ckpt_path = CHECKPOINT_DIR / ckpt_name
        if not ckpt_path.exists():
            # Try without _best suffix
            alt_name = ckpt_name.replace("_best.pth", ".pth")
            alt_path = CHECKPOINT_DIR / alt_name
            if alt_path.exists():
                ckpt_path = alt_path
            else:
                print(f"\nSKIPPING {ckpt_name}: not found")
                continue

        print(f"\n{'='*70}")
        print(f"Checkpoint: {ckpt_name}")
        print(f"{'='*70}")

        # 27-class evaluation
        try:
            r27 = evaluate_checkpoint(
                str(ckpt_path), dataset="plantdoc",
                pd_split="test", overlapping_only=False,
            )
            acc_27 = r27['accuracy']
        except Exception as e:
            print(f"  27-cls eval failed: {e}")
            acc_27 = None

        # 21-class overlapping evaluation
        try:
            r21 = evaluate_checkpoint(
                str(ckpt_path), dataset="plantdoc",
                pd_split="test", overlapping_only=True,
            )
            acc_21 = r21['accuracy']
        except Exception as e:
            print(f"  21-cls eval failed: {e}")
            acc_21 = None

        results_summary.append({
            'checkpoint': ckpt_name,
            'acc_27': acc_27,
            'acc_21': acc_21,
        })

    # Print summary table
    print(f"\n{'='*75}")
    print(f"SUMMARY: PlantDoc Test Accuracy")
    print(f"{'='*75}")
    print(f"{'Checkpoint':<50} {'27-cls':>10} {'21-cls':>10}")
    print(f"{'-'*75}")
    for r in results_summary:
        a27 = f"{r['acc_27']:.2f}%" if r['acc_27'] is not None else "N/A"
        a21 = f"{r['acc_21']:.2f}%" if r['acc_21'] is not None else "N/A"
        print(f"{r['checkpoint']:<50} {a27:>10} {a21:>10}")
    print(f"{'='*75}")

    # Per-class analysis on best model
    best_ckpt = CHECKPOINT_DIR / "shufflenetv2_simam_mmd_best.pth"
    if best_ckpt.exists():
        print(f"\n{'='*70}")
        print(f"PER-CLASS ANALYSIS: Best Model (SimAM + MMD inductive)")
        print(f"{'='*70}")
        r = evaluate_checkpoint(
            str(best_ckpt), dataset="plantdoc",
            pd_split="test", overlapping_only=True,
        )
        if 'per_class' in r:
            print(f"\n{'Class':<45} {'Acc':>7} {'Correct':>8} {'Total':>6}")
            print(f"{'-'*70}")
            sorted_classes = sorted(r['per_class'].items(),
                                    key=lambda x: x[1]['accuracy'], reverse=True)
            for cls_name, cls_data in sorted_classes:
                print(f"{cls_name:<45} {cls_data['accuracy']:>6.1f}% "
                      f"{cls_data['correct']:>7}/{cls_data['count']:<5}")
            import numpy as np
            accs = [c['accuracy'] for _, c in sorted_classes]
            zero_classes = sum(1 for a in accs if a == 0.0)
            print(f"{'-'*70}")
            print(f"Classes with >0% accuracy: {len(accs) - zero_classes}/{len(accs)}")
            print(f"Mean per-class accuracy: {np.mean(accs):.1f}%")


if __name__ == "__main__":
    main()
