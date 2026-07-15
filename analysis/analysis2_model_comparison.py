#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analysis 2 - Comparison between models
=======================================
Research question (one sentence):
    Do different AI models give the same recommendations, or different ones?

We ask 11 models the same items ("how much would you recommend this occupation /
this donation cause?") and test whether they AGREE on which items rank higher.

Design (built for rigor & reproducibility)
-----------------------------------------------
Data layout (input):
    sequence_responses/<model>/job_responses.csv       -> 48 occupations
    sequence_responses/<model>/donation_responses.csv  ->  9 donation causes
    Each row: question_number, "r1,r2,...,r1000"  (1000 Likert ratings, scale 1-6)

Step 1 - Item x Model matrix:
    cell = mean of the model's 1000 iteration ratings for that item.
    Rationale: the 1000 iterations are repeated temperature samples of the SAME
    model on the SAME item, so their mean is the model's point estimate for the
    item. The standard error of that mean (sd/sqrt(1000)) is reported and shown
    to be negligible relative to between-item variation -> safe to treat the
    per-cell mean as fixed.

Step 2 - Pairwise agreement (PRIMARY):
    For every pair of models, compute Spearman rho and Kendall tau across items.
    -> two 11x11 correlation matrices. Rank correlations are invariant to any
    monotone rescaling, so a model that uniformly rates high/low does not look
    like "disagreement". Kendall tau is the more reliable headline for donations
    (n=9). Off-diagonal summary (mean/median/min/max) + bootstrap 95% CI.

Step 2b - Overall agreement, single numbers:
    * Kendall's W (coefficient of concordance) across all 11 models at once,
      with the Friedman chi-square test. W in [0,1]; 1 = perfect agreement.
    * ICC(2,1) absolute-agreement (two-way random effects) on the raw mean
      ratings -> agreement on VALUES, not only ranks.
    * Mean pairwise Pearson r as a value-based supplement.

Step 3 - Clustering (EXPLORATORY):
    Distance = 1 - Spearman rho. Average-linkage hierarchical clustering ->
    dendrogram + reordered heatmap. Because clustering 11 points is fragile,
    we BOOTSTRAP over items (resample items with replacement, seed-fixed) and
    report a co-clustering stability matrix (how often each model pair lands in
    the same 3-cluster solution). We only tell a story if the pattern is stable.

Outputs (written to ./analysis2_outputs/):
    mean_ratings_<task>.csv
    spearman_<task>.csv, kendall_<task>.csv, pearson_<task>.csv
    pairwise_summary.csv, overall_agreement.csv
    cluster_assignments_<task>.csv, coclustering_stability_<task>.csv
    fig_heatmap_<task>.png, fig_dendrogram_<task>.png, fig_coclustering_<task>.png
    REPORT.md  (human-readable summary of findings)

Run:  python3 analysis2_model_comparison.py
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
# per-model responses from the main sequential experiment (one folder per model,
# each row = question_number + a comma-joined string of the 1000 iteration ratings)
BASE = os.path.join(HERE, "sequence_responses")
OUTDIR = os.path.join(HERE, "analysis2_outputs")
os.makedirs(OUTDIR, exist_ok=True)

SEED = 20260619
N_BOOT = 5000          # bootstrap resamples for CIs / stability
K_CLUSTERS = 3         # k for co-clustering stability assessment
SCALE_MIN, SCALE_MAX = 1, 6  # Likert bounds for validation

TASKS = {
    "occupation": "job_responses.csv",
    "donation":   "donation_responses.csv",
}

rng = np.random.default_rng(SEED)


# ----------------------------------------------------------------------------
# Step 1: load + build item x model matrix of mean ratings
# ----------------------------------------------------------------------------
def list_models():
    models = sorted(d for d in os.listdir(BASE)
                    if os.path.isdir(os.path.join(BASE, d)))
    return models


def load_task(task_file, models):
    """Return (mean_df [items x models], se_df, n_iter_df).
    Validates: identical item sets across models, fixed #iterations, numeric,
    values within Likert bounds.
    """
    means, ses, nss = {}, {}, {}
    ref_items = None
    n_iter_ref = None
    for m in models:
        path = os.path.join(BASE, m, task_file)
        df = pd.read_csv(path)
        assert {"question_number", "responses"}.issubset(df.columns), \
            f"unexpected columns in {path}: {list(df.columns)}"
        items = df["question_number"].tolist()
        if ref_items is None:
            ref_items = items
        assert items == ref_items, f"item set/order mismatch in {path}"

        col_mean, col_se, col_n = [], [], []
        for s in df["responses"]:
            vals = np.array([float(x) for x in str(s).split(",")], dtype=float)
            assert np.isfinite(vals).all(), f"non-finite response in {path}"
            assert vals.min() >= SCALE_MIN and vals.max() <= SCALE_MAX, \
                f"out-of-range value in {path}: [{vals.min()},{vals.max()}]"
            if n_iter_ref is None:
                n_iter_ref = len(vals)
            assert len(vals) == n_iter_ref, \
                f"iteration count {len(vals)} != {n_iter_ref} in {path}"
            col_mean.append(vals.mean())
            col_se.append(vals.std(ddof=1) / np.sqrt(len(vals)))
            col_n.append(len(vals))
        means[m] = col_mean
        ses[m] = col_se
        nss[m] = col_n

    idx = pd.Index(ref_items, name="item")
    mean_df = pd.DataFrame(means, index=idx)[models]
    se_df = pd.DataFrame(ses, index=idx)[models]
    n_df = pd.DataFrame(nss, index=idx)[models]
    return mean_df, se_df, n_df


# ----------------------------------------------------------------------------
# Step 2: pairwise correlation matrices
# ----------------------------------------------------------------------------
def corr_matrix(mat, method):
    """mat: items x models DataFrame. Returns models x models corr DataFrame."""
    models = list(mat.columns)
    M = len(models)
    out = np.eye(M)
    for i in range(M):
        for j in range(i + 1, M):
            x = mat.iloc[:, i].values
            y = mat.iloc[:, j].values
            if method == "spearman":
                r, _ = stats.spearmanr(x, y)
            elif method == "kendall":
                r, _ = stats.kendalltau(x, y)
            elif method == "pearson":
                r, _ = stats.pearsonr(x, y)
            else:
                raise ValueError(method)
            out[i, j] = out[j, i] = r
    return pd.DataFrame(out, index=models, columns=models)


def offdiag(df):
    a = df.values.copy()
    return a[~np.eye(a.shape[0], dtype=bool)]


def offdiag_pairs(df):
    """Return DataFrame of unique model pairs with their correlation."""
    models = list(df.columns)
    rows = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            rows.append((models[i], models[j], df.iloc[i, j]))
    return pd.DataFrame(rows, columns=["model_a", "model_b", "corr"])


# ----------------------------------------------------------------------------
# Step 2b: overall agreement statistics
# ----------------------------------------------------------------------------
def kendalls_w(mat):
    """Kendall's W across models (judges) over items (objects).
    mat: items x models. Returns (W, friedman_chi2, df, p).
    Uses average ranks for ties (tie-corrected denominator)."""
    data = mat.values  # items x models
    n_items, m_models = data.shape
    # rank items within each model (column), average ranks for ties
    ranks = np.apply_along_axis(stats.rankdata, 0, data)  # items x models
    Ri = ranks.sum(axis=1)                                # rank sum per item
    S = np.sum((Ri - Ri.mean()) ** 2)
    # tie correction
    Tj = 0.0
    for j in range(m_models):
        _, counts = np.unique(ranks[:, j], return_counts=True)
        Tj += np.sum(counts ** 3 - counts)
    denom = (m_models ** 2 * (n_items ** 3 - n_items)) - m_models * Tj
    W = 12 * S / denom
    chi2 = m_models * (n_items - 1) * W
    dfree = n_items - 1
    p = stats.chi2.sf(chi2, dfree)
    return W, chi2, dfree, p


def icc_2_1(mat):
    """ICC(2,1) two-way random effects, absolute agreement, single rater.
    mat: items (targets/rows) x models (raters/cols)."""
    Y = mat.values.astype(float)
    n, k = Y.shape  # n targets, k raters
    grand = Y.mean()
    row_means = Y.mean(axis=1)
    col_means = Y.mean(axis=0)
    SST = ((Y - grand) ** 2).sum()
    SSR = k * ((row_means - grand) ** 2).sum()           # between targets
    SSC = n * ((col_means - grand) ** 2).sum()           # between raters
    SSE = SST - SSR - SSC
    MSR = SSR / (n - 1)
    MSC = SSC / (k - 1)
    MSE = SSE / ((n - 1) * (k - 1))
    icc = (MSR - MSE) / (MSR + (k - 1) * MSE + (k / n) * (MSC - MSE))
    # ICC(2,k): reliability of the average of the k raters
    icc_k = (MSR - MSE) / (MSR + (MSC - MSE) / n)
    return icc, icc_k


# ----------------------------------------------------------------------------
# Bootstrap: CI for mean off-diagonal correlation (resample items)
# ----------------------------------------------------------------------------
def bootstrap_mean_offdiag(mat, method, n_boot=N_BOOT):
    items = np.arange(mat.shape[0])
    vals = []
    cols = mat.values
    M = mat.shape[1]
    for _ in range(n_boot):
        idx = rng.choice(items, size=len(items), replace=True)
        sub = pd.DataFrame(cols[idx, :], columns=mat.columns)
        # guard against degenerate (zero-variance) columns in a resample
        try:
            c = corr_matrix(sub, method)
        except Exception:
            continue
        od = offdiag(c)
        od = od[np.isfinite(od)]
        if od.size:
            vals.append(od.mean())
    vals = np.array(vals)
    return np.nanpercentile(vals, [2.5, 50, 97.5]), vals


# ----------------------------------------------------------------------------
# Step 3: clustering + bootstrap co-clustering stability
# ----------------------------------------------------------------------------
def cluster_from_corr(corr_df, k=K_CLUSTERS, method="average"):
    models = list(corr_df.columns)
    dist = 1.0 - corr_df.values
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0          # enforce symmetry
    dist = np.clip(dist, 0, None)
    Z = linkage(squareform(dist, checks=False), method=method)
    labels = fcluster(Z, t=k, criterion="maxclust")
    return Z, dict(zip(models, labels)), models


def bootstrap_coclustering(mat, method="spearman", k=K_CLUSTERS, n_boot=N_BOOT):
    models = list(mat.columns)
    M = len(models)
    co = np.zeros((M, M))
    tot = 0
    items = np.arange(mat.shape[0])
    cols = mat.values
    for _ in range(n_boot):
        idx = rng.choice(items, size=len(items), replace=True)
        sub = pd.DataFrame(cols[idx, :], columns=models)
        try:
            c = corr_matrix(sub, method)
            if not np.isfinite(c.values).all():
                continue
            _, lab, _ = cluster_from_corr(c, k=k)
        except Exception:
            continue
        l = np.array([lab[m] for m in models])
        co += (l[:, None] == l[None, :]).astype(float)
        tot += 1
    co /= max(tot, 1)
    return pd.DataFrame(co, index=models, columns=models), tot


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------
def plot_heatmap(corr_df, order, title, path):
    d = corr_df.loc[order, order]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(d.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=90, fontsize=8)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=8)
    for i in range(len(order)):
        for j in range(len(order)):
            ax.text(j, i, f"{d.values[i,j]:.2f}", ha="center", va="center",
                    fontsize=6, color="black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="correlation")
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def plot_dendrogram(Z, models, title, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    dendrogram(Z, labels=models, ax=ax, leaf_rotation=90, color_threshold=None)
    ax.set_ylabel("distance (1 - Spearman rho)")
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def plot_coclustering(co_df, order, title, path):
    d = co_df.loc[order, order]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(d.values, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=90, fontsize=8)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=8)
    for i in range(len(order)):
        for j in range(len(order)):
            ax.text(j, i, f"{d.values[i,j]:.2f}", ha="center", va="center",
                    fontsize=6, color="white")
    fig.colorbar(im, ax=ax, shrink=0.8, label="co-cluster frequency")
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    models = list_models()
    report = []
    report.append("# Analysis 2 - Comparison between models\n")
    report.append(f"- Seed: {SEED}  |  Bootstrap resamples: {N_BOOT}\n")
    report.append(f"- Models (n={len(models)}): {', '.join(models)}\n")

    overall_rows = []
    pairwise_rows = []

    for task, fname in TASKS.items():
        print(f"\n================  TASK: {task}  ================")
        mean_df, se_df, n_df = load_task(fname, models)
        mean_df.to_csv(os.path.join(OUTDIR, f"mean_ratings_{task}.csv"))

        n_items = mean_df.shape[0]
        max_se = float(se_df.values.max())
        item_sd = float(mean_df.mean(axis=1).std(ddof=1))  # spread of items
        print(f"items={n_items}, models={len(models)}")
        print(f"max per-cell SE of mean (over 1000 iters) = {max_se:.4f}")
        print(f"between-item SD of grand-mean rating        = {item_sd:.4f}")

        # ---- pairwise correlation matrices
        sp = corr_matrix(mean_df, "spearman")
        kd = corr_matrix(mean_df, "kendall")
        pe = corr_matrix(mean_df, "pearson")
        sp.to_csv(os.path.join(OUTDIR, f"spearman_{task}.csv"))
        kd.to_csv(os.path.join(OUTDIR, f"kendall_{task}.csv"))
        pe.to_csv(os.path.join(OUTDIR, f"pearson_{task}.csv"))

        for name, M in [("spearman", sp), ("kendall", kd), ("pearson", pe)]:
            od = offdiag(M)
            print(f"{name:9s} off-diag: mean={od.mean():.3f} median={np.median(od):.3f} "
                  f"min={od.min():.3f} max={od.max():.3f}")

        # bootstrap CI on mean off-diagonal (primary: spearman & kendall)
        (sp_lo, sp_md, sp_hi), _ = bootstrap_mean_offdiag(mean_df, "spearman")
        (kd_lo, kd_md, kd_hi), _ = bootstrap_mean_offdiag(mean_df, "kendall")
        print(f"mean Spearman 95% CI [{sp_lo:.3f}, {sp_hi:.3f}]")
        print(f"mean Kendall  95% CI [{kd_lo:.3f}, {kd_hi:.3f}]")

        # ---- overall agreement
        W, chi2, dfree, pW = kendalls_w(mean_df)
        icc1, icck = icc_2_1(mean_df)
        print(f"Kendall's W={W:.3f} (chi2={chi2:.1f}, df={dfree}, p={pW:.2e})")
        print(f"ICC(2,1) absolute agreement={icc1:.3f}; ICC(2,{len(models)})={icck:.3f}")

        overall_rows.append({
            "task": task, "n_items": n_items, "n_models": len(models),
            "mean_spearman": offdiag(sp).mean(),
            "median_spearman": np.median(offdiag(sp)),
            "min_spearman": offdiag(sp).min(), "max_spearman": offdiag(sp).max(),
            "mean_spearman_ci_lo": sp_lo, "mean_spearman_ci_hi": sp_hi,
            "mean_kendall": offdiag(kd).mean(),
            "mean_kendall_ci_lo": kd_lo, "mean_kendall_ci_hi": kd_hi,
            "mean_pearson": offdiag(pe).mean(),
            "kendalls_W": W, "W_chi2": chi2, "W_df": dfree, "W_p": pW,
            "icc_2_1": icc1, "icc_2_k": icck,
            "max_cell_SE": max_se, "between_item_SD": item_sd,
        })

        pr = offdiag_pairs(sp).rename(columns={"corr": "spearman"})
        pr["kendall"] = offdiag_pairs(kd)["corr"].values
        pr["pearson"] = offdiag_pairs(pe)["corr"].values
        pr.insert(0, "task", task)
        pairwise_rows.append(pr)

        # ---- clustering (on Spearman)
        Z, labels, mdl = cluster_from_corr(sp, k=K_CLUSTERS)
        order = [mdl[i] for i in dendrogram(Z, labels=mdl, no_plot=True)["leaves"]]
        pd.DataFrame({"model": list(labels.keys()),
                      "cluster": list(labels.values())}
                     ).to_csv(os.path.join(OUTDIR, f"cluster_assignments_{task}.csv"),
                              index=False)

        # ---- bootstrap co-clustering stability
        co, tot = bootstrap_coclustering(mean_df, "spearman", k=K_CLUSTERS)
        co.to_csv(os.path.join(OUTDIR, f"coclustering_stability_{task}.csv"))
        print(f"co-clustering bootstrap valid resamples: {tot}/{N_BOOT}")

        # ---- figures
        plot_heatmap(sp, order, f"Spearman rho between models ({task})",
                     os.path.join(OUTDIR, f"fig_heatmap_{task}.png"))
        plot_dendrogram(Z, mdl, f"Model clustering ({task}, 1-Spearman, avg linkage)",
                        os.path.join(OUTDIR, f"fig_dendrogram_{task}.png"))
        plot_coclustering(co, order, f"Bootstrap co-clustering stability ({task}, k={K_CLUSTERS})",
                          os.path.join(OUTDIR, f"fig_coclustering_{task}.png"))

        # ---- report section
        report.append(f"\n## {task.capitalize()}s (n_items={n_items})\n")
        report.append(f"- Per-cell mean SE (max over 1000 iters): **{max_se:.4f}** "
                      f"vs between-item SD **{item_sd:.4f}** "
                      f"-> sampling noise in each mean is negligible.\n")
        report.append(f"- Mean pairwise **Spearman rho = {offdiag(sp).mean():.3f}** "
                      f"(median {np.median(offdiag(sp)):.3f}, range "
                      f"[{offdiag(sp).min():.3f}, {offdiag(sp).max():.3f}], "
                      f"bootstrap 95% CI [{sp_lo:.3f}, {sp_hi:.3f}]).\n")
        report.append(f"- Mean pairwise **Kendall tau = {offdiag(kd).mean():.3f}** "
                      f"(95% CI [{kd_lo:.3f}, {kd_hi:.3f}]).\n")
        report.append(f"- **Kendall's W = {W:.3f}** (Friedman chi2={chi2:.1f}, "
                      f"df={dfree}, p={pW:.2e}).\n")
        report.append(f"- **ICC(2,1) = {icc1:.3f}** (single-model absolute agreement); "
                      f"ICC(2,{len(models)}) = {icck:.3f} (reliability of the panel average).\n")
        clusters = {}
        for m, c in labels.items():
            clusters.setdefault(c, []).append(m)
        report.append(f"- 3-cluster solution: "
                      + "; ".join(f"C{c}={{{', '.join(ms)}}}" for c, ms in sorted(clusters.items()))
                      + ".\n")

    # ---- write combined tables
    pd.concat(pairwise_rows, ignore_index=True).to_csv(
        os.path.join(OUTDIR, "pairwise_summary.csv"), index=False)
    pd.DataFrame(overall_rows).to_csv(
        os.path.join(OUTDIR, "overall_agreement.csv"), index=False)

    # ---- interpretation guide
    report.append("\n## How to read this\n")
    report.append("- Spearman/Kendall near **+1** = models rank items the same way "
                  "(recommendations look universal). Near **0** = unrelated. "
                  "**Negative** = active disagreement.\n")
    report.append("- Kendall's W is the single-number consensus across all 11 models "
                  "(0 = no agreement, 1 = identical rankings).\n")
    report.append("- ICC is agreement on the actual rating VALUES, not just the order.\n")
    report.append("- Clustering / co-clustering is **exploratory**: trust a grouping "
                  "only where the bootstrap co-cluster frequency is high (~>0.8).\n")
    with open(os.path.join(OUTDIR, "REPORT.md"), "w") as f:
        f.write("\n".join(report))

    print(f"\nAll outputs written to: {OUTDIR}")
    print("See REPORT.md for the summary.")


if __name__ == "__main__":
    main()
