"""
Generate paper figures for PlantDA-Lite.

Produces:
    1. Training curves  -> paper/figures/fig_training_curves.png
    2. Ablation bar chart -> paper/figures/fig_ablation_bar.png

Usage:
    python src/plot_figures.py
"""

import json
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
LOGS_DIR     = PROJECT_ROOT / "results" / "training_logs"
RESULTS_DIR  = PROJECT_ROOT / "results" / "baselines"
OUT_DIR      = PROJECT_ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# IEEE-friendly style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family":      "serif",
    "font.size":        9,
    "axes.titlesize":   9,
    "axes.labelsize":   9,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "legend.fontsize":  8,
    "figure.dpi":       300,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
})

# ===========================================================================
# Figure 1 — Training curves: inductive vs transductive (side by side)
# ===========================================================================
def plot_training_curves():
    df_ind   = pd.read_csv(LOGS_DIR / "shufflenetv2_simam_mmd_train.csv")
    df_trans = pd.read_csv(LOGS_DIR / "shufflenetv2_simam_mmd_transductive_train.csv")

    # --- (a) Inductive ---
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.plot(df_ind["epoch"], df_ind["train_acc"],
            color="steelblue", linewidth=1.2, label="Train Acc")
    ax.plot(df_ind["epoch"], df_ind["val_acc"],
            color="steelblue", linewidth=1.2, linestyle="--", label="Val Acc")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("PlantVillage Accuracy (%)")
    ax.set_ylim(85, 102)
    ax.set_xlim(1, len(df_ind))
    ax.legend(loc="lower right")
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.set_title("Inductive MMD — PlantDoc Test Acc: 27.97%", fontsize=8.5)
    plt.tight_layout()
    out_ind = OUT_DIR / "fig_training_inductive.png"
    plt.savefig(out_ind)
    plt.close()
    print(f"Saved: {out_ind}")

    # --- (b) Transductive ---
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.plot(df_trans["epoch"], df_trans["train_acc"],
            color="darkorange", linewidth=1.2, label="Train Acc")
    ax.plot(df_trans["epoch"], df_trans["val_acc"],
            color="darkorange", linewidth=1.2, linestyle="--", label="Val Acc")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("PlantVillage Accuracy (%)")
    ax.set_ylim(85, 102)
    ax.set_xlim(1, len(df_trans))
    ax.legend(loc="lower right", fontsize=6.5)
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.set_title("Transductive MMD — PlantDoc Test Acc: 20.40%", fontsize=8.5)

    flatline_epoch = df_trans[df_trans["train_acc"] >= 100.0]["epoch"].min()
    if not pd.isna(flatline_epoch):
        ax.axvline(x=flatline_epoch, color="red", linewidth=0.8,
                   linestyle=":", alpha=0.8)
        ax.text(flatline_epoch - 0.5, 87,
                f"100% train\nacc @ ep.{int(flatline_epoch)}",
                color="red", fontsize=7, va="bottom", ha="right")

    plt.tight_layout()
    out_trans = OUT_DIR / "fig_training_transductive.png"
    plt.savefig(out_trans)
    plt.close()
    print(f"Saved: {out_trans}")


# ===========================================================================
# Figure 2 — Ablation bar chart (PlantDoc test accuracy)
# ===========================================================================
def plot_ablation_bar():
    # ------------------------------------------------------------------
    # Data: (label, pdtest_acc, color_group)
    #   group 0 = baselines (grey)
    #   group 1 = attention/augment (light blue)
    #   group 2 = MMD (dark blue / highlight)
    #   group 3 = transductive (orange — failure case)
    # ------------------------------------------------------------------
    entries = [
        ("MobileNetV3-Small",              19.07, 0),
        ("GhostNet",                        9.75, 0),
        ("ShuffleNetV2",                   22.03, 0),
        ("+ SimAM",                        22.46, 1),
        ("+ SimAM + RandAugment",          22.46, 1),
        ("+ SimAM + CutMix",               19.49, 1),
        ("+ SimAM + RA + CM",              19.49, 1),
        ("+ SimAM + BgSwap",               22.46, 1),
        ("+ SimAM + MMD (inductive)",      27.97, 2),
        ("+ SimAM + RA + CM + MMD",        27.12, 2),
        ("+ SimAM + MMD (transductive)",   20.40, 3),
    ]

    labels   = [e[0] for e in entries]
    values   = [e[1] for e in entries]
    groups   = [e[2] for e in entries]

    color_map = {
        0: "#888888",   # grey  — baselines
        1: "#7BAFD4",   # light blue — attention/aug
        2: "#1F4E79",   # dark blue  — MMD best
        3: "#E07B39",   # orange     — transductive failure
    }
    colors = [color_map[g] for g in groups]

    fig, ax = plt.subplots(figsize=(7.0, 4.0))   # full IEEE two-column width, taller for legend room

    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, edgecolor="white", linewidth=0.5, width=0.65)

    # Value labels on top of each bar
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.4,
                f"{val:.1f}",
                ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=7.5)
    ax.set_ylabel("PlantDoc Test Accuracy (%)")
    ax.set_ylim(0, 37)   # extra headroom so legend sits above bars
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    ax.set_title("Ablation Study: PlantVillage→PlantDoc Cross-Domain Accuracy")

    # Legend — placed in upper left to avoid the tall MMD bar on the right
    legend_handles = [
        mpatches.Patch(color=color_map[0], label="Baseline architectures"),
        mpatches.Patch(color=color_map[1], label="Attention / augmentation"),
        mpatches.Patch(color=color_map[2], label="MMD domain adaptation"),
        mpatches.Patch(color=color_map[3], label="Transductive MMD"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=7.5)

    out = OUT_DIR / "fig_ablation_bar.png"
    plt.tight_layout()
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out}")


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    print("Generating paper figures...")
    plot_training_curves()
    plot_ablation_bar()
    print(f"\nAll figures saved to: {OUT_DIR}")
    print("\nWhat to check in each figure:")
    print("  fig_training_curves.png  (two side-by-side panels)")
    print("    LEFT panel (inductive, blue):")
    print("      - Curve rises steeply, plateaus ~99%, train and val lines close")
    print("      - X-axis ends at ~33 epochs (early stopping)")
    print("    RIGHT panel (transductive, orange):")
    print("      - Train acc hits 100% and flatlines — you should see a clear plateau at top")
    print("      - Red dotted vertical line marks where 100% train acc is first reached")
    print("      - Val acc should be lower and possibly slightly declining after that point")
    print()
    print("  fig_ablation_bar.png")
    print("    - Dark blue bar (MMD inductive) should be tallest at 27.97%")
    print("    - Orange bar (transductive) should be clearly lower than MMD inductive")
    print("    - CutMix bars should be visibly lower than SimAM baseline")
    print("    - GhostNet should be the shortest bar at 9.75%")
