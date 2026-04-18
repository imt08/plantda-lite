"""
Batch re-evaluation: run all checkpoints on PlantDoc test split
with overlapping-only (21-class) AND all (27-class) evaluation.

Skips checkpoints that already have saved results.
Runs per-class analysis on the best model.

Saves:
  results/baselines/<stem>_plantdoc_eval_pdtest.json              (27-cls)
  results/baselines/<stem>_plantdoc_eval_pdtest_overlapping.json  (21-cls)
  results/baselines/batch_overlapping_summary.json                (summary)
  results/baselines/<best>_perclass.json                          (per-class)

Usage:
    python src/eval_all_overlapping.py
    python src/eval_all_overlapping.py --force   # re-run even if results exist
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from config import RESULTS_DIR
from evaluate import evaluate_checkpoint
from utils import save_results

CHECKPOINT_DIR = Path(__file__).parent.parent / "checkpoints"
RESULTS_BASELINES = RESULTS_DIR / "baselines"

CHECKPOINTS = [
    "mobilenetv3_small_best.pth",
    "ghostnet_best.pth",
    "shufflenetv2_best.pth",
    "shufflenetv2_simam_best.pth",
    "shufflenetv2_simam_randaug_best.pth",
    "shufflenetv2_simam_cutmix_best.pth",
    "shufflenetv2_simam_randaug_cutmix_best.pth",
    "shufflenetv2_simam_bgswap_best.pth",
    "shufflenetv2_simam_mmd_best.pth",
    "shufflenetv2_simam_randaug_cutmix_mmd_best.pth",
    "shufflenetv2_simam_mmd_transductive_best.pth",
]

BEST_MODEL = "shufflenetv2_simam_mmd_best.pth"


def result_exists(stem: str, suffix: str) -> bool:
    return (RESULTS_BASELINES / f"{stem}_plantdoc_eval_pdtest{suffix}.json").exists()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--force', action='store_true', help='Re-run even if results exist')
    args = parser.parse_args()

    RESULTS_BASELINES.mkdir(parents=True, exist_ok=True)
    summary = []

    for ckpt_name in CHECKPOINTS:
        ckpt_path = CHECKPOINT_DIR / ckpt_name
        if not ckpt_path.exists():
            alt_path = CHECKPOINT_DIR / ckpt_name.replace("_best.pth", ".pth")
            if alt_path.exists():
                ckpt_path = alt_path
            else:
                print(f"\nSKIPPING {ckpt_name}: not found")
                continue

        stem = ckpt_path.stem

        # --- 27-class ---
        acc_27 = None
        out_27 = RESULTS_BASELINES / f"{stem}_plantdoc_eval_pdtest.json"
        if not args.force and out_27.exists():
            with open(out_27) as f:
                acc_27 = json.load(f).get('accuracy')
            print(f"\n[skip] {ckpt_name} 27-cls: {acc_27:.2f}% (already saved)")
        else:
            print(f"\n{'='*70}")
            print(f"Evaluating: {ckpt_name} (27-cls)")
            try:
                r27 = evaluate_checkpoint(str(ckpt_path), dataset="plantdoc",
                                          pd_split="test", overlapping_only=False)
                acc_27 = r27['accuracy']
                save_results(r27, f"{stem}_plantdoc_eval_pdtest", subdir="baselines")
            except Exception as e:
                print(f"  27-cls eval failed: {e}")

        # --- 21-class overlapping ---
        acc_21 = None
        out_21 = RESULTS_BASELINES / f"{stem}_plantdoc_eval_pdtest_overlapping.json"
        if not args.force and out_21.exists():
            with open(out_21) as f:
                acc_21 = json.load(f).get('accuracy')
            print(f"[skip] {ckpt_name} 21-cls: {acc_21:.2f}% (already saved)")
        else:
            print(f"Evaluating: {ckpt_name} (21-cls overlapping)")
            try:
                r21 = evaluate_checkpoint(str(ckpt_path), dataset="plantdoc",
                                          pd_split="test", overlapping_only=True)
                acc_21 = r21['accuracy']
                save_results(r21, f"{stem}_plantdoc_eval_pdtest_overlapping", subdir="baselines")
            except Exception as e:
                print(f"  21-cls eval failed: {e}")

        summary.append({'checkpoint': ckpt_name, 'acc_27': acc_27, 'acc_21': acc_21})

    # --- Print & save summary ---
    print(f"\n{'='*75}")
    print(f"SUMMARY: PlantDoc Test Accuracy")
    print(f"{'='*75}")
    print(f"{'Checkpoint':<50} {'27-cls':>10} {'21-cls':>10}")
    print(f"{'-'*75}")
    for r in summary:
        a27 = f"{r['acc_27']:.2f}%" if r['acc_27'] is not None else "N/A"
        a21 = f"{r['acc_21']:.2f}%" if r['acc_21'] is not None else "N/A"
        print(f"{r['checkpoint']:<50} {a27:>10} {a21:>10}")
    print(f"{'='*75}")

    summary_path = RESULTS_BASELINES / "batch_overlapping_summary.json"
    with open(summary_path, 'w') as f:
        json.dump({'timestamp': datetime.now().isoformat(), 'results': summary}, f, indent=2)
    print(f"\nSummary saved → {summary_path}")

    # --- Per-class analysis on best model ---
    best_ckpt = CHECKPOINT_DIR / BEST_MODEL
    if best_ckpt.exists():
        print(f"\n{'='*70}")
        print(f"PER-CLASS ANALYSIS: {BEST_MODEL}")
        print(f"{'='*70}")
        r = evaluate_checkpoint(str(best_ckpt), dataset="plantdoc",
                                pd_split="test", overlapping_only=True)
        if 'per_class' in r:
            print(f"\n{'Class':<45} {'Acc':>7} {'Correct':>8} {'Total':>6}")
            print(f"{'-'*70}")
            sorted_classes = sorted(r['per_class'].items(),
                                    key=lambda x: x[1]['accuracy'], reverse=True)
            for cls_name, cls_data in sorted_classes:
                print(f"{cls_name:<45} {cls_data['accuracy']:>6.1f}% "
                      f"{cls_data['correct']:>7}/{cls_data['count']:<5}")
            accs = [c['accuracy'] for _, c in sorted_classes]
            zero_classes = sum(1 for a in accs if a == 0.0)
            print(f"{'-'*70}")
            print(f"Classes with >0% accuracy: {len(accs) - zero_classes}/{len(accs)}")
            print(f"Mean per-class accuracy: {np.mean(accs):.1f}%")

            perclass_path = RESULTS_BASELINES / f"{best_ckpt.stem}_perclass.json"
            save_results(r, f"{best_ckpt.stem}_perclass", subdir="baselines")
            print(f"Per-class results saved → {perclass_path.name}")


if __name__ == "__main__":
    main()
