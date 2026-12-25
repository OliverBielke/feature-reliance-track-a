"""Track A: plot our suppression results in the style of Burgert et al. (NeurIPS 2025), and next to the paper's values.

The paper's figures (arXiv 2509.20234v4) are matplotlib defaults: one panel per file, tab10 colours, round markers,
grid on, ticks/legend 12 pt, axis labels 14 pt, y = "Accuracy Fraction (vs. No Suppression)" in [0, 1.05],
x = suppression strength with 0 = no suppression, patch grids up to 12 (MI panels: y range widened only if a value
falls outside [0, 1.05]). Their y values are chance-corrected relative
accuracy (Eq. 11), which is what we compute here: (A_sup - 1/C) / (A_orig - 1/C).

Inputs
  <runs>/*_eval_seed1/eval_logs/**/summary_<dataset>_resnet50.csv   (from the Kaggle eval notebooks; CV datasets only,
      run folders matching --exclude skipped, default "lrbatch"; each dataset must come from one run folder)
  analysis/paper_values_digitized.csv   (values read from the marker positions in the paper's SVG figures: CV Fig. 4 a-c
      and Fig. 13 a-c; MI Fig. 4 d-f and Fig. 13 d-f, all five MedMNIST datasets. MI grayscale points that sit exactly on the y=0 axis line
      may be negative values clipped by the paper's axis range)

Outputs in <runs>/figures/ (--metric mac, default) or <runs>/figures_micro/ (--metric mic, same file names)
  paper_style/cv_pretrained_<protocol>.{pdf,png}      our version of each panel of Fig. 4 (a-c) and Fig. 13 (a-c)
  paper_style/mi_scratch_<protocol>.{pdf,png}         our version of Fig. 4 (d-f) and Fig. 13 (d-f), MI models from scratch
  ours_vs_paper/mi_<protocol>.{pdf,png}               MI: ours (solid) vs paper (dashed), our datasets only
  ours_vs_paper/overview_mi.{pdf,png}                 all six MI protocols in one 2x3 figure (Fig. 4 d-f, Fig. 13 d-f)
  ours_vs_paper_mi.csv
  paper_style/mi_scratch_lrbatch_<protocol>.{pdf,png}  the same panels for the MI models of the authors' code as published
  ours_vs_paper/overview_mi_lrepoch_vs_lrbatch.{pdf,png}  per-epoch (solid) vs per-batch (dash-dot) MI models
  relative_accuracy_mi_lrbatch.csv
  paper_style/domain_comparison_<protocol>.{pdf,png}  our CV curve of Fig. 5 (mean +- 1 sigma over our datasets)
  ours_vs_paper/<protocol>.{pdf,png}                  ours (solid) vs paper (dashed), same colours
  ours_vs_paper/cv_average_<protocol>.{pdf,png}       mean over the same datasets, ours vs paper
  ours_vs_paper/overview.{pdf,png}                    all six protocols in one 2x3 figure
  relative_accuracy_all.csv, ours_vs_paper.csv

Usage (from the repo folder): python analysis/plot_reliance_curves.py [--runs ../track_a_runs] [--exclude lrbatch] [--metric mac|mic]
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "DejaVu Sans"                             # matplotlib default, as in the paper

NUM_CLASSES = {"imagenet": 1000, "flowers102": 102, "caltech101": 101, "oxfordiiitpet": 37, "stl10": 10,
               "bloodmnist": 8, "dermamnist": 7, "retinamnist": 5}
ORDER = ["imagenet", "caltech101", "flowers102", "oxfordiiitpet", "stl10"]  # paper's legend order
COLORS = {"imagenet": "#2ca02c", "caltech101": "#1f77b4", "flowers102": "#ff7f0e",
          "oxfordiiitpet": "#d62728", "stl10": "#9467bd"}                 # the paper's colour for each dataset
YLABEL = "Accuracy Fraction (vs. No Suppression)"
# paper: "imagenet (from scratch)" = the authors' own model; ours is torchvision IMAGENET1K_V1 (no fine-tuning)
LEGEND = {"imagenet": "imagenet (torchvision V1)"}
MI_DATASETS = ["bloodmnist", "dermamnist", "retinamnist"]               # MedMNIST, trained from scratch (Fig. 4 d-f)
# the paper's MI colours, read from the legend of its Fig. 4 (d-f) SVGs (tab10 in the order blood, chest, derma, path,
# retina, so they repeat the CV colours; CV and MI are never drawn in the same panel)
MI_COLORS = {"bloodmnist": "#1f77b4", "chestmnist": "#ff7f0e", "dermamnist": "#2ca02c", "pathmnist": "#d62728",
             "retinamnist": "#9467bd"}
COLORS.update(MI_COLORS)
MAX_GRID = 12
# accuracy that feeds the relative accuracy: "mac" = macro (class-averaged, our default so far) or "mic" = micro
# (overall). The paper does not say which it uses; its DermaMNIST and Caltech101 curves match micro (TRACK_A_NOTES.md).
# For balanced test sets both are identical. Set from --metric in main().
METRIC = "mac"                                                             # the paper plots grids 2..12

# protocol -> sort column, x positions (level 0 = no suppression), tick labels, x label, paper figure
PROTOCOLS = {
    "resize_patch_shuffle": dict(sort="grid_size", x=[0, 2, 4, 6, 8, 10, 12], ticks=None, xlabel="Grid Size", fig="Fig. 4a"),
    "resize_bilateral": dict(sort="bilateral_d", x=list(range(7)), ticks=["0", "4", "6", "8", "10", "12", "14"], xlabel="d", fig="Fig. 4b"),
    "resize_grayscale": dict(sort="gray_alpha", x=[0, 0.2, 0.4, 0.6, 0.8, 1.0], ticks=["0", "0.2", "0.4", "0.6", "0.8", "1.0"], xlabel="alpha", fig="Fig. 4c"),
    "resize_patch_rotation": dict(sort="grid_size", x=[0, 2, 4, 6, 8, 10, 12], ticks=None, xlabel="Grid Size", fig="Fig. 13a"),
    "resize_gaussianblur2": dict(sort="gaussian_sigma", x=list(range(8)),
                                 ticks=["0", "(3, 0.33)", "", "(7, 1.0)", "", "(11, 1.66)", "", "(15, 2.33)"],
                                 xlabel="(k, sigma)", fig="Fig. 13b"),
    "resize_channel_shuffle": dict(sort=None, x=[0, 1], ticks=None, xlabel="alpha", fig="Fig. 13c"),
}
DOMAIN_PROTOCOLS = ["resize_patch_shuffle", "resize_bilateral", "resize_grayscale"]   # Fig. 5 (a-c)
CV_DATASETS = ["caltech101", "flowers102", "oxfordiiitpet", "stl10"]   # fine-tuned CV datasets: the Fig. 5 average excludes ImageNet


def METRIC_TAG():
    """Overview titles say which accuracy was used when it is not the default (macro)."""
    return "" if METRIC == "mac" else ", micro acc."


def load_ours(runs, exclude, require=None):
    """Summary CSVs of all *_eval_seed1 run folders, except folders whose name contains a pattern in `exclude`
    (default: the MI lr_step=batch models, which are kept only for the reproducibility discussion) and datasets
    without a class count in NUM_CLASSES. Each dataset must come from exactly one run folder, so two versions of the
    same model can never be mixed in one curve."""
    frames, skipped, folder_of = [], {}, {}
    for path in sorted(glob.glob(os.path.join(runs, "*_eval_seed1", "eval_logs", "**", "summary_*_resnet50.csv"), recursive=True)):
        run = os.path.relpath(path, runs).split(os.sep)[0]
        ds = os.path.basename(path)[len("summary_"):-len("_resnet50.csv")]
        if require is not None and require not in run:
            continue
        if any(pat in run for pat in exclude):
            skipped.setdefault(f"{run} (excluded by --exclude)", []).append(ds); continue
        if ds not in NUM_CLASSES:
            skipped.setdefault(f"{run} (no class count)", []).append(ds); continue
        assert folder_of.setdefault(ds, run) == run, f"{ds} found in two run folders: {folder_of[ds]} and {run}"
        df = pd.read_csv(path)
        clean = df.loc[df.protocol == "resize_no_suppression", f"test_acc{METRIC}"]
        assert len(clean) == 1, f"{path}: expected one no-suppression result"
        chance = 1 / NUM_CLASSES[ds]
        df["dataset"], df[f"clean_acc{METRIC}"] = ds, clean.iloc[0]
        df[f"rel_acc{METRIC}"] = (df[f"test_acc{METRIC}"] - chance) / (clean.iloc[0] - chance)
        df["source"] = os.path.relpath(path, runs)
        frames.append(df)
    for k, v in skipped.items():
        print(f"skipped {k}: {', '.join(v)}")
    assert frames, f"no summary CSVs found under {runs}"
    return pd.concat(frames, ignore_index=True)


def ours_curve(df, ds, protocol):
    """Relative accuracy per level: level 0 = 1 (no suppression), then the settings in increasing strength."""
    spec = PROTOCOLS[protocol]
    d = df[(df.dataset == ds) & (df.protocol == protocol)]
    if spec["sort"] == "grid_size":
        d = d[d.grid_size <= MAX_GRID]
    if spec["sort"]:
        d = d.sort_values(spec["sort"])
    y = np.r_[1.0, d[f"rel_acc{METRIC}"].values]
    assert len(y) == len(spec["x"]), f"{ds} {protocol}: {len(y)} levels, expected {len(spec['x'])}"
    return y


def paper_curve(paper, ds, protocol):
    d = paper[(paper.dataset == ds) & (paper.protocol == protocol)].sort_values("level")
    return d.rel_acc_paper.values if len(d) else None


def paper_axes(ax, protocol, fontsize=12, labelsize=14, ylim=(0, 1.05)):
    spec = PROTOCOLS[protocol]
    ax.set_ylim(*ylim)
    ax.grid(True)
    if spec["ticks"]:
        ax.set_xticks(spec["x"], spec["ticks"])
    elif protocol == "resize_channel_shuffle":
        ax.set_xticks([0, 1])
    ax.set_xlabel(spec["xlabel"], fontsize=labelsize)
    ax.set_ylabel(YLABEL, fontsize=labelsize)
    ax.tick_params(labelsize=fontsize)


def save(fig, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def paper_style_panels(df, datasets, out_dir):
    for protocol, spec in PROTOCOLS.items():
        fig, ax = plt.subplots()                                      # matplotlib default 6.4 x 4.8 in, as the paper
        for ds in datasets:
            ax.plot(spec["x"], ours_curve(df, ds, protocol), marker="o", color=COLORS[ds], label=LEGEND.get(ds, f"{ds} (pretrained)"))
        paper_axes(ax, protocol)
        ax.legend(fontsize=12)
        save(fig, os.path.join(out_dir, f"cv_pretrained_{protocol}"))


def y_range(curves):
    """The paper's [0, 1.05], widened only as far as needed to show every value."""
    curves = [np.asarray(c, dtype=float) for c in curves if c is not None]
    lo = min(0.0, min(np.nanmin(c) for c in curves) - 0.05)
    hi = max(1.05, max(np.nanmax(c) for c in curves) + 0.05)
    return lo, hi


def mi_fig(protocol):
    """Paper panel for MI: Fig. 4 and Fig. 13 have CV in row a-c and MI in row d-f."""
    fig = PROTOCOLS[protocol]["fig"]
    return fig[:-1] + {"a": "d", "b": "e", "c": "f"}[fig[-1]]


def mi_comparison(df, paper, datasets, out_dir):
    """MI: ours (solid) vs the paper's digitized Fig. 4 (d-f) and Fig. 13 (d-f) (dashed), for the MI datasets we trained."""
    rows = []
    fig_all, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    for ax_all, protocol in zip(axes.flat, PROTOCOLS):
        spec = PROTOCOLS[protocol]
        curves = [ours_curve(df, ds, protocol) for ds in datasets] + [paper_curve(paper, ds, protocol) for ds in datasets]
        ylim = y_range(curves)
        fig, ax = plt.subplots()
        comparison_panel(ax, df, paper, datasets, protocol, ylim=ylim)
        save(fig, os.path.join(out_dir, f"mi_{protocol}"))
        comparison_panel(ax_all, df, paper, datasets, protocol, fontsize=10, labelsize=11,
                         legend=protocol == "resize_patch_shuffle", ylim=ylim)
        ax_all.set_title(f"{mi_fig(protocol)}: {protocol.replace('resize_', '')} (MI){METRIC_TAG()}", fontsize=12)
        for ds in datasets:
            o, p = ours_curve(df, ds, protocol), paper_curve(paper, ds, protocol)
            for lvl, (x, yo) in enumerate(zip(spec["x"], o)):
                if lvl == 0:
                    continue
                yp = p[lvl] if p is not None else np.nan
                rows.append(dict(protocol=protocol, dataset=ds, level=lvl, x=x,
                                 tick=spec["ticks"][lvl] if spec["ticks"] else x,
                                 rel_acc_ours=round(yo, 4), rel_acc_paper=yp, diff=round(yo - yp, 4)))
    fig_all.tight_layout()
    save(fig_all, os.path.join(out_dir, "overview_mi"))
    return pd.DataFrame(rows)


def mi_panels(df, datasets, out_dir, prefix="mi_scratch_", label="from scratch", ls="-"):
    """Our version of Fig. 4 (d-f) and Fig. 13 (d-f): MI models trained from scratch, shape / texture / colour suppression.
    The y range is the paper's [0, 1.05] unless a value lies outside it (relative accuracy can leave [0, 1] when the
    clean accuracy is close to chance); then it is widened and a dotted line marks 0 and 1."""
    for protocol in PROTOCOLS:
        spec = PROTOCOLS[protocol]
        curves = {ds: ours_curve(df, ds, protocol) for ds in datasets}
        lo, hi = y_range(curves.values())
        fig, ax = plt.subplots()
        for ds, y in curves.items():
            ax.plot(spec["x"], y, marker="o", ls=ls, color=MI_COLORS[ds], label=f"{ds} ({label})")
        paper_axes(ax, protocol, ylim=(lo, hi))
        if (lo, hi) != (0.0, 1.05):
            for yv in (0, 1):
                ax.axhline(yv, color="black", lw=0.8, ls=":")
        ax.legend(fontsize=12)
        save(fig, os.path.join(out_dir, f"{prefix}{protocol}"))


def mi_version_overlay(df_epoch, df_batch, datasets, out_dir):
    """MI: per-epoch models (solid) vs the authors' code as published, per-batch StepLR (dash-dot), 2x3 figure.
    The per-batch models are close to chance on DermaMNIST and RetinaMNIST, so their relative accuracy is unstable."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    for ax, protocol in zip(axes.flat, PROTOCOLS):
        spec = PROTOCOLS[protocol]
        ce = {ds: ours_curve(df_epoch, ds, protocol) for ds in datasets}
        cb = {ds: ours_curve(df_batch, ds, protocol) for ds in datasets}
        lo, hi = y_range(list(ce.values()) + list(cb.values()))
        for ds in datasets:
            ax.plot(spec["x"], ce[ds], marker="o", color=MI_COLORS[ds])
            ax.plot(spec["x"], cb[ds], marker="s", ls="-.", mfc="white", color=MI_COLORS[ds])
        paper_axes(ax, protocol, fontsize=10, labelsize=11, ylim=(lo, hi))
        if (lo, hi) != (0.0, 1.05):
            for yv in (0, 1):
                ax.axhline(yv, color="black", lw=0.8, ls=":")
        ax.set_title(f"{protocol.replace('resize_', '')} (MI): per-epoch vs per-batch{METRIC_TAG()}", fontsize=11)
        if protocol == "resize_patch_shuffle":
            handles = [Line2D([], [], color=MI_COLORS[ds], marker="o", label=ds) for ds in datasets] + [
                Line2D([], [], color="black", marker="o", label="per-epoch LR step (ours)"),
                Line2D([], [], color="black", ls="-.", marker="s", mfc="white", label="per-batch (authors' code)")]
            ax.legend(handles=handles, fontsize=8)
    fig.tight_layout()
    save(fig, os.path.join(out_dir, "overview_mi_lrepoch_vs_lrbatch"))


def mean_sd(curves):
    a = np.vstack(curves)
    return a.mean(0), a.std(0)                                        # population SD, as in the paper's Fig. 5


def paper_style_domain(df, datasets, out_dir):
    cv = [d for d in datasets if d in CV_DATASETS]
    for protocol in DOMAIN_PROTOCOLS:
        spec = PROTOCOLS[protocol]
        m, s = mean_sd([ours_curve(df, ds, protocol) for ds in cv])
        fig, ax = plt.subplots()
        ax.errorbar(spec["x"], m, yerr=s, marker="o", color=COLORS["flowers102"], capsize=4, label="CV (pretrained)")
        paper_axes(ax, protocol)
        ax.legend(fontsize=12)
        save(fig, os.path.join(out_dir, f"domain_comparison_{protocol}"))


def comparison_panel(ax, df, paper, datasets, protocol, fontsize=12, labelsize=14, legend=True, ylim=(0, 1.05)):
    spec = PROTOCOLS[protocol]
    for ds in datasets:
        ax.plot(spec["x"], ours_curve(df, ds, protocol), marker="o", color=COLORS[ds])
        p = paper_curve(paper, ds, protocol)
        if p is not None:
            ax.plot(spec["x"], p, ls="--", marker="o", mfc="white", color=COLORS[ds], alpha=0.9)
    paper_axes(ax, protocol, fontsize, labelsize, ylim=ylim)
    if tuple(ylim) != (0, 1.05):
        for yv in (0, 1):
            ax.axhline(yv, color="black", lw=0.8, ls=":")
    if legend:
        handles = [Line2D([], [], color=COLORS[ds], marker="o", label=LEGEND.get(ds, ds)) for ds in datasets] + [
            Line2D([], [], color="black", marker="o", label="ours (Track A)"),
            Line2D([], [], color="black", ls="--", marker="o", mfc="white", label="paper")]
        ax.legend(handles=handles, fontsize=fontsize - 2)


def comparison_figures(df, paper, datasets, out_dir):
    rows = []
    for protocol, spec in PROTOCOLS.items():
        fig, ax = plt.subplots()
        comparison_panel(ax, df, paper, datasets, protocol)
        save(fig, os.path.join(out_dir, protocol))
        for ds in datasets:
            o, p = ours_curve(df, ds, protocol), paper_curve(paper, ds, protocol)
            for lvl, (x, yo) in enumerate(zip(spec["x"], o)):
                if lvl == 0:
                    continue
                yp = p[lvl] if p is not None else np.nan
                rows.append(dict(protocol=protocol, dataset=ds, level=lvl, x=x,
                                 tick=spec["ticks"][lvl] if spec["ticks"] else x,
                                 rel_acc_ours=round(yo, 4), rel_acc_paper=yp, diff=round(yo - yp, 4)))
    cv = [d for d in datasets if d in CV_DATASETS]
    for protocol in DOMAIN_PROTOCOLS:
        spec = PROTOCOLS[protocol]
        m, s = mean_sd([ours_curve(df, ds, protocol) for ds in cv])
        pm, ps = mean_sd([paper_curve(paper, ds, protocol) for ds in cv])
        fig, ax = plt.subplots()
        ax.errorbar(spec["x"], m, yerr=s, marker="o", color=COLORS["flowers102"], capsize=4, label="CV (pretrained), ours")
        ax.errorbar(spec["x"], pm, yerr=ps, marker="o", mfc="white", ls="--", color="#7f7f7f", capsize=4,
                    label="CV (pretrained), paper")
        paper_axes(ax, protocol)
        ax.legend(fontsize=12, title=f"mean ± 1σ over {len(cv)} CV datasets", title_fontsize=10)
        save(fig, os.path.join(out_dir, f"cv_average_{protocol}"))
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    for ax, protocol in zip(axes.flat, PROTOCOLS):
        comparison_panel(ax, df, paper, datasets, protocol, fontsize=10, labelsize=11, legend=protocol == "resize_patch_shuffle")
        ax.set_title(f"{PROTOCOLS[protocol]['fig']}: {protocol.replace('resize_', '')}{METRIC_TAG()}", fontsize=12)
    fig.tight_layout()
    save(fig, os.path.join(out_dir, "overview"))
    return pd.DataFrame(rows)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(here, "..", "..", "track_a_runs"))
    ap.add_argument("--paper", default=os.path.join(here, "paper_values_digitized.csv"))
    ap.add_argument("--domains", nargs="+", choices=["cv", "mi"], default=["cv", "mi"],
                    help="which figures to (re)write: cv = Fig. 4 a-c, Fig. 13, Fig. 5 and ours-vs-paper; mi = Fig. 4 d-f and Fig. 13 d-f")
    ap.add_argument("--exclude", nargs="*", default=["lrbatch"],
                    help="skip run folders whose name contains any of these (default: lrbatch = MI models trained with "
                         "the authors' per-batch scheduler stepping); pass --exclude with no value to keep all")
    ap.add_argument("--metric", choices=["mac", "mic"], default="mac",
                    help="accuracy behind the relative accuracy: mac = macro (writes figures/), mic = micro (writes "
                         "figures_micro/, so the macro figures are never overwritten)")
    args = ap.parse_args()
    global METRIC
    METRIC = args.metric
    runs = os.path.abspath(args.runs)
    df, paper = load_ours(runs, args.exclude), pd.read_csv(args.paper)
    datasets = [d for d in ORDER if d in set(df.dataset)]                 # CV datasets (paper order)
    mi = [d for d in MI_DATASETS if d in set(df.dataset)]
    print("results per dataset:", df.groupby("dataset").size().to_dict())
    out = os.path.join(runs, "figures" if METRIC == "mac" else "figures_micro")
    os.makedirs(out, exist_ok=True)

    cols = ["dataset", "protocol", "grid_size", "bilateral_d", "sigma_color", "gaussian_k", "gaussian_sigma",
            "nlmeans_h", "gray_alpha", "test_accmac", "test_accmic", f"clean_acc{METRIC}", f"rel_acc{METRIC}", "source"]
    df[cols].sort_values(["dataset", "protocol"]).to_csv(os.path.join(out, "relative_accuracy_all.csv"), index=False)

    if "cv" in args.domains:
        paper_style_panels(df, datasets, os.path.join(out, "paper_style"))
        paper_style_domain(df, datasets, os.path.join(out, "paper_style"))
        cmp = comparison_figures(df, paper, datasets, os.path.join(out, "ours_vs_paper"))
        cmp.to_csv(os.path.join(out, "ours_vs_paper.csv"), index=False)
        print("mean |ours - paper| per protocol:")
        print(cmp.groupby("protocol")["diff"].apply(lambda d: d.abs().mean()).round(3).to_string())
    if "mi" in args.domains and mi:
        mi_panels(df, mi, os.path.join(out, "paper_style"))
        cmp_mi = mi_comparison(df, paper, mi, os.path.join(out, "ours_vs_paper"))
        cmp_mi.to_csv(os.path.join(out, "ours_vs_paper_mi.csv"), index=False)
        print("MI mean |ours - paper| per protocol and dataset:")
        print(cmp_mi.pivot_table(index="dataset", columns="protocol", values="diff",
                                 aggfunc=lambda d: d.abs().mean()).round(3).to_string())
        # per-batch (authors' code as published) MI models: own panels and an overlay with the per-epoch ones
        df_b = load_ours(runs, [], require="lrbatch")
        mi_b = [d for d in MI_DATASETS if d in set(df_b.dataset)]
        if mi_b:
            mi_panels(df_b, mi_b, os.path.join(out, "paper_style"), prefix="mi_scratch_lrbatch_",
                      label="per-batch LR step", ls="-.")
            mi_version_overlay(df, df_b, [d for d in mi if d in mi_b], os.path.join(out, "ours_vs_paper"))
            df_b[cols].sort_values(["dataset", "protocol"]).to_csv(os.path.join(out, "relative_accuracy_mi_lrbatch.csv"), index=False)
    print("wrote figures to", out)


if __name__ == "__main__":
    main()
