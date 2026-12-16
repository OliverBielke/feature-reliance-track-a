"""Track A: plot suppression curves in the layout of Burgert et al. (NeurIPS 2025).

Reads the per-dataset summary CSVs written by the Kaggle eval notebooks and plots
relative accuracy (paper Eq. 11): (A_sup - 1/C) / (A_orig - 1/C), i.e. chance = 0, clean = 1.

Figures (PDF + PNG) written to <runs>/figures/:
  fig4_cv_finetuned.*     ~ paper Fig. 4a-c (top row): patch shuffle / bilateral filter / grayscale,
                            one line per dataset (no ImageNet: we did not evaluate the ImageNet model)
  fig13_cv_finetuned.*    ~ paper Fig. 13 (top row): patch rotation / Gaussian blur / channel shuffle
  fig5_cv_average.*       ~ paper Fig. 5, CV curve only: mean over our datasets, 1-sigma error bars
and relative_accuracy_all.csv with every setting for every dataset.

Usage: python analysis/plot_reliance_curves.py [--runs ../track_a_runs]
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NUM_CLASSES = {"flowers102": 102, "caltech101": 101, "oxfordiiitpet": 37, "stl10": 10}
LABELS = {"caltech101": "Caltech101", "flowers102": "Flowers102", "oxfordiiitpet": "Oxford-IIIT Pet", "stl10": "STL10"}
ORDER = ["caltech101", "flowers102", "oxfordiiitpet", "stl10"]          # paper's dataset order (minus ImageNet)
COLORS = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600"]))  # fixed per dataset
MARKERS = dict(zip(ORDER, ["o", "s", "^", "D"]))                         # second encoding besides colour
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

# protocol -> (panel title, column that sets the strength, tick label function)
PANELS_FIG4 = [
    ("resize_patch_shuffle", "Shape: Patch Shuffle", "grid_size", lambda r: f"{int(r.grid_size)}", "grid size"),
    ("resize_bilateral", "Texture: Bilateral Filter", "bilateral_d",
     lambda r: f"{int(r.bilateral_d)}/{int(r.sigma_color)}", "d / σ_color  (σ_space = 75)"),
    ("resize_grayscale", "Color: Grayscale", "gray_alpha", lambda r: f"{r.gray_alpha:g}", "gray α"),
]
PANELS_FIG13 = [
    ("resize_patch_rotation", "Shape: Patch Rotation", "grid_size", lambda r: f"{int(r.grid_size)}", "grid size"),
    ("resize_gaussianblur2", "Texture: Gaussian Blur", "gaussian_sigma",
     lambda r: f"{int(r.gaussian_k)}/{r.gaussian_sigma:g}", "kernel / σ"),
    ("resize_channel_shuffle", "Color: Channel Shuffle", None, None, ""),
]


def load(runs):
    frames = []
    for path in glob.glob(os.path.join(runs, "*_eval_seed1", "eval_logs", "**", "summary_*_resnet50.csv"), recursive=True):
        df = pd.read_csv(path)
        ds = os.path.basename(path)[len("summary_"):-len("_resnet50.csv")]
        clean = df.loc[df.protocol == "resize_no_suppression", "test_accmac"]
        assert len(clean) == 1, f"{path}: expected one no-suppression result"
        chance = 1 / NUM_CLASSES[ds]
        df["dataset"] = ds
        df["clean_accmac"] = clean.iloc[0]
        df["rel_accmac"] = (df.test_accmac - chance) / (clean.iloc[0] - chance)
        df["source"] = os.path.relpath(path, runs)
        frames.append(df)
    assert frames, f"no summary CSVs found under {runs}"
    return pd.concat(frames, ignore_index=True)


def style(ax, title, xlabel):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=8.5, color=INK2)
    ax.set_ylim(-0.05, 1.08)
    ax.axhline(0, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8)


def curve(df, ds, protocol, sort_col, tick):
    """Clean point (strength 0, rel. acc 1) followed by the protocol's settings in increasing strength."""
    d = df[(df.dataset == ds) & (df.protocol == protocol)].sort_values(sort_col)
    return ["orig"] + [tick(r) for r in d.itertuples()], np.r_[1.0, d.rel_accmac.values]


def per_dataset_figure(df, panels, datasets, title, out):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, (protocol, ptitle, sort_col, tick, xlabel) in zip(axes, panels):
        if sort_col is None:                       # single setting: one dot per dataset
            x = np.arange(len(datasets))
            for i, ds in enumerate(datasets):
                v = df[(df.dataset == ds) & (df.protocol == protocol)].rel_accmac.iloc[0]
                ax.plot([i], [v], MARKERS[ds], color=COLORS[ds], ms=8, mec="white", mew=1.5, zorder=3)
                ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color=INK)
            ax.set_xticks(x, [LABELS[d] for d in datasets], rotation=20)
            ax.set_xlim(-0.6, len(datasets) - 0.4)
        else:
            for ds in datasets:
                ticks, y = curve(df, ds, protocol, sort_col, tick)
                ax.plot(range(len(y)), y, "-", marker=MARKERS[ds], color=COLORS[ds], lw=2, ms=6,
                        mec="white", mew=1.2, label=LABELS[ds], zorder=3)
            ax.set_xticks(range(len(ticks)), ticks)
        style(ax, ptitle, xlabel)
    axes[0].set_ylabel("Relative accuracy", fontsize=9, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(datasets), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, fontsize=9, color=INK2, y=0.06)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    save(fig, out)


def average_figure(df, datasets, out):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, (protocol, ptitle, sort_col, tick, xlabel) in zip(axes, PANELS_FIG4):
        ys = []
        for ds in datasets:
            ticks, y = curve(df, ds, protocol, sort_col, tick)
            ys.append(y)
        ys = np.vstack(ys)
        m, s = ys.mean(0), ys.std(0)              # population SD over datasets (1 sigma)
        ax.errorbar(range(len(m)), m, yerr=s, color=COLORS["caltech101"], lw=2, marker="o", ms=6, mec="white",
                    mew=1.2, capsize=3, elinewidth=1, label=f"CV (mean ± 1σ over {len(datasets)} datasets)", zorder=3)
        ax.set_xticks(range(len(ticks)), ticks)
        style(ax, ptitle, xlabel)
    axes[0].set_ylabel("Relative accuracy", fontsize=9, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("ResNet50 fine-tuned from torchvision IMAGENET1K_V1 weights, seed 1. "
                 "Paper's CV average also includes ImageNet.", fontsize=9, color=INK2, y=0.06)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    save(fig, out)


def save(fig, out):
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out + ".{pdf,png}")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(here, "..", "..", "track_a_runs"))
    args = ap.parse_args()
    runs = os.path.abspath(args.runs)
    df = load(runs)
    datasets = [d for d in ORDER if d in set(df.dataset)]
    n = df.groupby("dataset").size()
    print("results per dataset:", n.to_dict())
    out_dir = os.path.join(runs, "figures")
    os.makedirs(out_dir, exist_ok=True)

    cols = ["dataset", "protocol", "grid_size", "bilateral_d", "sigma_color", "gaussian_k", "gaussian_sigma",
            "nlmeans_h", "gray_alpha", "test_accmac", "test_accmic", "clean_accmac", "rel_accmac", "source"]
    df[cols].sort_values(["dataset", "protocol"]).to_csv(os.path.join(out_dir, "relative_accuracy_all.csv"), index=False)

    note = "ResNet50 fine-tuned from torchvision IMAGENET1K_V1 weights (authors' ImageNet checkpoint unpublished), seed 1."
    per_dataset_figure(df, PANELS_FIG4, datasets, note, os.path.join(out_dir, "fig4_cv_finetuned"))
    per_dataset_figure(df, PANELS_FIG13, datasets, note, os.path.join(out_dir, "fig13_cv_finetuned"))
    average_figure(df, datasets, os.path.join(out_dir, "fig5_cv_average"))


if __name__ == "__main__":
    main()
