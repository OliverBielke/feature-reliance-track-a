"""Track A: MI training curves, the authors' code as published (per-batch StepLR) vs our per-epoch stepping.

Validation macro accuracy per epoch for both MI training versions, with the paper's maximum validation accuracy
(Table 7, macro) and chance (1/C). Line styles follow plot_reliance_curves.py: solid = per-epoch (lr_step=epoch),
dash-dot = per-batch (lr_step=batch, authors' code as published); colours = the paper's MI colours.

Inputs
  <runs>/bloodmnist_dermamnist_retinamnist_resnet50_scratch_lrbatch_v1/logs/<dataset>/resnet50/from_scratch/version_0/metrics.csv
  <runs>/bloodmnist_dermamnist_retinamnist_resnet50_scratch_lrepoch_v2/logs/<dataset>/resnet50/from_scratch/version_0/metrics.csv
Outputs in <runs>/figures/mi_training/
  val_accuracy_lrbatch_vs_lrepoch.{pdf,png}   one panel per dataset
  val_accuracy_summary.csv                    best val accmac / accmic and epoch per version, paper Table 7

Usage (from the repo folder): python analysis/plot_mi_training.py [--runs ../track_a_runs]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

plt.rcParams["font.family"] = "DejaVu Sans"

DATASETS = ["bloodmnist", "dermamnist", "retinamnist"]
NUM_CLASSES = {"bloodmnist": 8, "dermamnist": 7, "retinamnist": 5}
COLORS = {"bloodmnist": "#1f77b4", "dermamnist": "#2ca02c", "retinamnist": "#9467bd"}   # paper's MI colours
PAPER_VAL = {"bloodmnist": (0.9868, 0.9848), "dermamnist": (0.5444, 0.7906), "retinamnist": (0.4446, 0.5750)}  # Table 7 (macro, micro)
VERSIONS = {  # label, run folder, line style
    "epoch": ("per-epoch LR step (ours)", "bloodmnist_dermamnist_retinamnist_resnet50_scratch_lrepoch_v2", "-"),
    "batch": ("per-batch LR step (authors' code)", "bloodmnist_dermamnist_retinamnist_resnet50_scratch_lrbatch_v1", "-."),
}


def val_curve(runs, folder, ds):
    m = pd.read_csv(os.path.join(runs, folder, "logs", ds, "resnet50", "from_scratch", "version_0", "metrics.csv"))
    return m.dropna(subset=["val_accmac"])[["epoch", "val_accmac", "val_accmic"]].sort_values("epoch")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(here, "..", "..", "track_a_runs"))
    args = ap.parse_args()
    runs = os.path.abspath(args.runs)
    out = os.path.join(runs, "figures", "mi_training")
    os.makedirs(out, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    rows = []
    for ax, ds in zip(axes, DATASETS):
        for v, (label, folder, ls) in VERSIONS.items():
            c = val_curve(runs, folder, ds)
            ax.plot(c.epoch, c.val_accmac, ls=ls, color=COLORS[ds], lw=1.8)
            best = c.loc[c.val_accmac.idxmax()]
            ax.plot(best.epoch, best.val_accmac, marker="o", ms=6, color=COLORS[ds], mfc="white" if v == "batch" else COLORS[ds])
            rows.append(dict(dataset=ds, lr_step=v, best_val_accmac=round(best.val_accmac, 4),
                             val_accmic_at_best=round(best.val_accmic, 4), best_epoch=int(best.epoch),
                             paper_val_accmac=PAPER_VAL[ds][0], paper_val_accmic=PAPER_VAL[ds][1]))
        ax.axhline(PAPER_VAL[ds][0], color="black", ls="--", lw=1)
        ax.axhline(1 / NUM_CLASSES[ds], color="gray", ls=":", lw=1)
        for e in (16, 32, 48):                                        # per-epoch StepLR: LR ÷10 after these epochs
            ax.axvline(e - 0.5, color="#b0b0b0", lw=0.8, zorder=0)
        ax.set_title(ds, fontsize=12)
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("Validation accuracy (macro)", fontsize=12)
        ax.set_ylim(0, 1.0)
        ax.set_xlim(-1, 50)
        ax.grid(True, axis="y")
    handles = [Line2D([], [], color="black", ls=VERSIONS[v][2], lw=1.8, label=VERSIONS[v][0]) for v in VERSIONS] + [
        Line2D([], [], color="black", ls="--", lw=1, label="paper, Table 7 (best val)"),
        Line2D([], [], color="gray", ls=":", lw=1, label="chance (1/C)"),
        Line2D([], [], color="#b0b0b0", lw=0.8, label="per-epoch LR ÷10"),
        Line2D([], [], color="black", marker="o", ls="", label="best epoch (checkpoint)")]
    axes[0].legend(handles=handles, fontsize=9, loc="center right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"val_accuracy_lrbatch_vs_lrepoch.{ext}"), dpi=200, bbox_inches="tight")
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out, "val_accuracy_summary.csv"), index=False)
    print(summary.to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
