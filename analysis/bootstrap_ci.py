"""Track A: 95 % bootstrap confidence intervals for our relative-accuracy curves, and the overview figures with them.

Method (paired nonparametric percentile bootstrap over test images): draw N test images with replacement, recompute the
clean and the suppressed accuracy on the SAME draw, form (A_sup - 1/C) / (A_clean - 1/C), repeat --b times, take the
2.5th and 97.5th percentiles. All suppressions of one model share the draws. No retraining, no new test runs.

Covers: which test images happened to be in the test set. Does not cover: training seed, the random draw of the
shuffles/rotations (one evaluation seed), or sampling noise in the paper's own values (treated as fixed numbers).
Intervals are per point, not simultaneous: with many points, some miss by chance.

Labels: analysis/test_labels.npz (export_test_labels.py); ImageNet from imagenet_val_subset.csv in its run folder.
Before anything is computed, the labels must reproduce test_accmic AND test_accmac of all 69 saved test results.
Macro accuracy on a resample averages over the classes present in that resample.

Outputs in <runs>/figures_ci_micro/ (--metric mic, default) or <runs>/figures_ci_macro/ (--metric mac)
  bootstrap_ci.csv, overview_ci.{pdf,png} (CV), overview_mi_ci.{pdf,png} (MI, per-epoch models)
Usage (repo folder): python analysis/bootstrap_ci.py [--metric mic|mac] [--b 10000]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import plot_reliance_curves as prc

HERE = os.path.dirname(os.path.abspath(__file__))


def imagenet_labels(run_dir):
    wnid = np.sort(pd.read_csv(os.path.join(run_dir, "imagenet_val_subset.csv")).wnid.values)   # ImageFolder order
    return np.unique(wnid, return_inverse=True)[1]


def predictions(summary_path, summary):
    """Predicted class per image, one row per line of the summary CSV."""
    root = os.path.dirname(summary_path)
    files = glob.glob(os.path.join(root, "**", "tracking_test.parquet"), recursive=True)
    ds = os.path.basename(summary_path)[len("summary_"):-len("_resnet50.csv")]
    out = []
    for run_dir in summary.run_dir:
        hit = [f for f in files if os.path.dirname(f).endswith(os.sep + run_dir) and f"{os.sep}{ds}{os.sep}" in f]
        assert len(hit) == 1, f"{ds} {run_dir}: {len(hit)} prediction files"
        out.append(np.stack(pd.read_parquet(hit[0]).iloc[:, 0].values).argmax(1))
    return np.stack(out)


def accuracies(correct, y, C, w=None):
    """(micro, macro) for each row of `correct`; w: optional [B, N] image counts -> arrays [B, rows]."""
    w = np.ones((1, len(y)), np.float32) if w is None else w
    order = np.argsort(y, kind="stable")
    starts = np.searchsorted(y[order], np.unique(y))
    w, correct = w[:, order], correct[:, order]
    n_c = np.add.reduceat(w, starts, axis=1)
    mic, mac = np.empty((len(w), len(correct))), np.empty((len(w), len(correct)))
    for k, c in enumerate(correct):
        hits = np.add.reduceat(w * c, starts, axis=1)
        mic[:, k] = hits.sum(1) / n_c.sum(1)
        with np.errstate(invalid="ignore"):
            mac[:, k] = np.nanmean(hits / n_c, axis=1)
    return mic, mac


def check_labels(name, correct, y, C, summary):
    mic, mac = accuracies(correct, y, C)
    d = max(np.abs(mic[0] - summary.test_accmic).max(), np.abs(mac[0] - summary.test_accmac).max())
    assert d < 1e-5, f"{name}: labels do not reproduce the saved accuracies (max difference {d:.4f}); wrong labels/order"
    print(f"{name}: labels reproduce all {len(summary)} saved micro and macro accuracies (max difference {d:.0e})")


def bootstrap(correct, y, C, metric, B, seed, chunk=250):
    """Relative accuracy [B, rows]; row 0 of `correct` is the clean run."""
    rng, n, out = np.random.default_rng(seed), len(y), []
    for b in range(0, B, chunk):
        m = min(chunk, B - b)
        idx = rng.integers(0, n, (m, n)) + n * np.arange(m)[:, None]
        w = np.bincount(idx.ravel(), minlength=m * n).reshape(m, n).astype(np.float32)
        a = accuracies(correct, y, C, w)[0 if metric == "mic" else 1]
        out.append((a - 1 / C) / (a[:, :1] - 1 / C))
    return np.concatenate(out)


def model_ci(path, y, metric, B, seed):
    ds = os.path.basename(path)[len("summary_"):-len("_resnet50.csv")]
    run, C = path.split("_eval_seed1")[0].split(os.sep)[-1], prc.NUM_CLASSES[ds]
    s = pd.read_csv(path)
    pred = predictions(path, s)
    assert pred.shape[1] == len(y), f"{ds}: {pred.shape[1]} predictions, {len(y)} labels"
    correct = (pred == y).astype(np.float32)
    check_labels(f"{run} / {ds}", correct, y, C, s)
    rows = []
    for p, spec in prc.PROTOCOLS.items():
        d = s[s.protocol == p]
        if spec["sort"] == "grid_size":
            d = d[d.grid_size <= prc.MAX_GRID]
        if spec["sort"]:
            d = d.sort_values(spec["sort"])
        assert len(d) == len(spec["x"]) - 1, f"{ds} {p}: {len(d)} levels"
        rows += [(p, lvl, spec["x"][lvl], i) for lvl, i in enumerate(d.index, 1)]
    clean = s.index[s.protocol == "resize_no_suppression"]
    assert len(clean) == 1
    sel = correct[[clean[0]] + [r[3] for r in rows]]
    a = accuracies(sel, y, C)[0 if metric == "mic" else 1][0]
    rel = bootstrap(sel, y, C, metric, B, seed)
    lo, hi = np.percentile(rel, [2.5, 97.5], axis=0)
    return pd.DataFrame([dict(run=run, dataset=ds, n_test=len(y), protocol=p, level=lvl, x=x, acc_clean=a[0], acc=a[k],
                              rel_acc=(a[k] - 1 / C) / (a[0] - 1 / C), ci_low=lo[k], ci_high=hi[k])
                         for k, (p, lvl, x, _) in enumerate(rows, 1)])


def overview(df, ci, paper, datasets, out, mi):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    for ax, p in zip(axes.flat, prc.PROTOCOLS):
        c = ci[(ci.protocol == p) & ci.dataset.isin(datasets)]
        ylim = prc.y_range([c.ci_low, c.ci_high] + [prc.paper_curve(paper, d, p) for d in datasets])
        prc.comparison_panel(ax, df, paper, datasets, p, 10, 11, legend=p == "resize_patch_shuffle", ylim=ylim)
        for ds in datasets:
            d = c[c.dataset == ds].sort_values("level")
            # level 0 is 1 by construction, so its interval has zero width
            ax.fill_between(np.r_[prc.PROTOCOLS[p]["x"][0], d.x], np.r_[1, d.ci_low], np.r_[1, d.ci_high],
                            color=prc.COLORS[ds], alpha=0.2, lw=0)
        ax.set_title(f"{prc.mi_fig(p) if mi else prc.PROTOCOLS[p]['fig']}: {p.replace('resize_', '')}"
                     f"{' (MI)' if mi else ''}{prc.METRIC_TAG()}, bands: 95% bootstrap CI", fontsize=11)
    fig.tight_layout()
    prc.save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(HERE, "..", "..", "track_a_runs"))
    ap.add_argument("--labels", default=os.path.join(HERE, "test_labels.npz"))
    ap.add_argument("--paper", default=os.path.join(HERE, "paper_values_digitized.csv"))
    ap.add_argument("--metric", choices=["mic", "mac"], default="mic")
    ap.add_argument("--b", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    runs = os.path.abspath(args.runs)
    prc.METRIC = args.metric
    out = args.out or os.path.join(runs, "figures_ci_micro" if args.metric == "mic" else "figures_ci_macro")
    os.makedirs(out, exist_ok=True)
    labels = dict(np.load(args.labels)) if os.path.exists(args.labels) else {}
    paper, parts, missing = pd.read_csv(args.paper), [], []
    for path in sorted(glob.glob(os.path.join(runs, "*_eval_seed1", "eval_logs", "**", "summary_*_resnet50.csv"), recursive=True)):
        ds = os.path.basename(path)[len("summary_"):-len("_resnet50.csv")]
        run_dir = os.path.join(runs, os.path.relpath(path, runs).split(os.sep)[0])
        y = imagenet_labels(run_dir) if ds == "imagenet" else labels.get(ds)
        if y is None:
            missing.append(ds); continue
        parts.append(model_ci(path, np.asarray(y).astype(int), args.metric, args.b, args.seed))
    if missing:
        print("NO LABELS, skipped:", ", ".join(sorted(set(missing))), "(run export_test_labels.py)")
    ci = pd.concat(parts, ignore_index=True)
    p = paper[["dataset", "protocol", "level", "rel_acc_paper"]]
    ci = ci.merge(p, on=["dataset", "protocol", "level"], how="left", validate="m:1")
    ci["paper_in_ci"] = np.where(ci.rel_acc_paper.isna(), "", ci.rel_acc_paper.between(ci.ci_low, ci.ci_high).astype(str))
    ci.round(4).to_csv(os.path.join(out, "bootstrap_ci.csv"), index=False)
    main_ci, df = ci[~ci.run.str.contains("lrbatch")], prc.load_ours(runs, ["lrbatch"])
    for names, file, mi in ((prc.ORDER, "overview_ci", False), (prc.MI_DATASETS, "overview_mi_ci", True)):
        have = [d for d in names if d in set(main_ci.dataset)]
        if have:
            overview(df, main_ci, paper, have, os.path.join(out, file), mi)
    half = (ci.ci_high - ci.ci_low) / 2
    print(ci.assign(half_width=half, inside=ci.paper_in_ci == "True").groupby(["run", "dataset"]).agg(
        n_test=("n_test", "first"), points=("x", "size"), median_half_width=("half_width", "median"),
        max_half_width=("half_width", "max"), paper_inside=("inside", "sum")).round(4).to_string())
    print("wrote", out)


if __name__ == "__main__":
    main()
