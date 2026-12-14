"""Static report figures (PNG) from results/evaluation.json.

    python scripts/make_figures.py        → results/figures/*.png

Same visual language as the dashboard: cosine = blue, Jaccard = orange,
variants as paler/dashed members of the same family, recessive grid.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
E = json.loads((ROOT / "results/evaluation.json").read_text())
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)
M, CMP, CON = E["measures"], E["comparison"], E["consistency"]

INK, INK2, GRID = "#1b3350", "#51637a", "#e7ecf1"
COS, COS_P, JAC, JAC_P, GRAY = "#257de0", "#84b9f3", "#f47230", "#f6a67c", "#a9b5c3"
LABEL = {"jaccard": "Jaccard (word sets)", "cosine": "Cosine (TF-IDF)", "cosine_sublinear": "Cosine (log-TF-IDF)",
         "cosine_tf": "Cosine (raw TF)", "ochiai": "Ochiai (binary cosine)", "weighted_jaccard": "Weighted Jaccard",
         "shingle_jaccard": "Jaccard (2-shingles)", "minhash": "MinHash Jaccard"}
STYLE = {"cosine": (COS, "-", 2.4), "jaccard": (JAC, "-", 2.4), "cosine_sublinear": (COS_P, "--", 1.8),
         "weighted_jaccard": (JAC_P, "--", 1.8), "cosine_tf": (GRAY, ":", 1.4), "ochiai": (GRAY, "-.", 1.4),
         "shingle_jaccard": (GRAY, (0, (6, 2)), 1.4), "minhash": (GRAY, (0, (1, 2)), 1.4)}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#c3ceda", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 10,
    "axes.titlecolor": INK, "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 100,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def line(ax, x, y, m, **kw):
    c, ls, w = STYLE[m]
    ax.plot(x, y, color=c, linestyle=ls, linewidth=w, label=LABEL[m], **kw)


pct = matplotlib.ticker.PercentFormatter(1.0, decimals=0)

# 1. Precision@k + MAP dot plot -------------------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
ks = np.arange(1, 51)
for m in ["cosine_tf", "ochiai", "shingle_jaccard", "minhash", "cosine_sublinear", "weighted_jaccard", "cosine", "jaccard"]:
    line(a, ks, M[m]["precision_curve"], m)
a.set(xlabel="k (number of results)", ylabel="Precision@k", title="Precision@k (leave-one-out, 2,126 queries)")
a.yaxis.set_major_formatter(pct)
a.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7.5)
order = sorted(LABEL, key=lambda m: M[m]["map"])
for i, m in enumerate(order):
    lo, hi = M[m]["map_ci"]
    b.plot([lo, hi], [i, i], color=INK2, lw=1.2)
    b.scatter(M[m]["map"], i, s=70, color=STYLE[m][0], edgecolor="white", linewidth=1.2, zorder=3)
    b.text(hi + 0.006, i, f"{M[m]['map']:.3f}", va="center", fontsize=8, color=INK)
b.set_yticks(range(len(order)), [LABEL[m] for m in order])
b.set(xlabel="mean average precision (95% bootstrap CI)", title="MAP of every measure", xlim=(0.38, 0.66))
save(fig, "fig_retrieval")

# 2. Score comparison: density + separation --------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(10, 3.3), gridspec_kw={"width_ratios": [1.15, 1, 1]})
h = CMP["hist2d"]
z = np.array(h["counts"], float).T
z = np.log10(z, out=np.full_like(z, np.nan), where=z > 0)
blue = LinearSegmentedColormap.from_list("b", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
im = axs[0].pcolormesh(h["x_edges"], h["y_edges"], z, cmap=blue, shading="flat")
axs[0].grid(False)
cb = fig.colorbar(im, ax=axs[0], fraction=0.05, pad=0.02)
cb.set_label("log₁₀ pairs", color=INK2)
cr = CMP["correlation"]
axs[0].set(xlabel="Jaccard", ylabel="cosine (TF-IDF)", title="All 2.26 M pairs")
axs[0].text(0.03, 0.97, f"Pearson {cr['pearson']:.2f}\nSpearman {cr['spearman']:.2f}\nKendall {cr['kendall']:.2f}",
            transform=axs[0].transAxes, va="top", fontsize=8, color=INK,
            bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
for ax, m, col in [(axs[1], "cosine", COS), (axs[2], "jaccard", JAC)]:
    s = M[m]["separation"]
    e = np.array(s["hist_edges"])
    mid = (e[:-1] + e[1:]) / 2
    ax.fill_between(mid, s["hist_same"], color=col, alpha=.22, lw=0)
    ax.plot(mid, s["hist_same"], color=col, lw=2, label="same category")
    ax.plot(mid, s["hist_diff"], color=GRAY, lw=2, ls=":", label="different category")
    ax.set(xlabel=f"{m} score", ylabel="density", title=f"{'Cosine' if m == 'cosine' else 'Jaccard'}: ROC-AUC {s['auc']:.3f}")
    ax.legend()
save(fig, "fig_scores")

# 3. Category heatmaps ---------------------------------------------------------------
cats = E["dataset"]["categories"]
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.6))
for ax, m, cols in [(axs[0], "cosine", ["#f2f7fe", "#1757ac"]), (axs[1], "jaccard", ["#fff4ee", "#b44a12"])]:
    z = np.array(M[m]["category_means"])
    ax.imshow(z, cmap=LinearSegmentedColormap.from_list(m, cols))
    ax.grid(False)
    ax.set_xticks(range(5), cats, rotation=30, ha="right")
    ax.set_yticks(range(5), cats)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{z[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if z[i, j] > z.min() + 0.6 * (z.max() - z.min()) else INK)
    ax.set_title(f"Mean {'cosine' if m == 'cosine' else 'Jaccard'} between categories")
save(fig, "fig_heatmaps")

# 4. Consistency: overlap, query length ---------------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.3))
ov = CMP["topk_overlap"]
xs = list(ov)
a.bar([f"top-{k}" for k in xs], [ov[k] for k in xs], color=INK, width=0.5)
for i, k in enumerate(xs):
    a.text(i, ov[k] + 0.02, f"{ov[k]:.0%}", ha="center", fontsize=8, color=INK)
a.set(ylim=(0, 1), ylabel="articles in both lists", title="Agreement of cosine and Jaccard top-k lists")
a.yaxis.set_major_formatter(pct)
a.text(0.98, 0.95, f"RBO {CMP['rbo_mean']:.2f} · per-query Spearman {CMP['per_query_spearman']['mean']:.2f}",
       transform=a.transAxes, ha="right", fontsize=8, color=INK2)
lab = [str(x) for x in CON["lengths"]]
for m in ["cosine_sublinear", "weighted_jaccard", "cosine", "jaccard"]:
    line(b, lab, CON["query_length_p5"][m], m, marker="o", markersize=4)
b.set(xlabel="words in the query (first n of an article)", ylabel="Precision@5", title="Effect of query length")
b.yaxis.set_major_formatter(pct)
b.legend(loc="lower right")
save(fig, "fig_consistency")

# 5. Robustness to deletion / replacement --------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.2), sharey=True)
lv = [f"{int(p * 100)}%" for p in CON["noise_levels"]]
for ax, kind, t in [(axs[0], "deletion", "words deleted from the query"), (axs[1], "replacement", "words replaced at random")]:
    for m in ["cosine_sublinear", "weighted_jaccard", "cosine", "jaccard"]:
        line(ax, lv, CON[kind]["top10_stability"][m], m, marker="o", markersize=4)
    ax.set(xlabel=t, title=f"Top-10 stability: {kind}")
    ax.yaxis.set_major_formatter(pct)
axs[0].set_ylabel("share of original top-10 kept")
axs[0].legend(loc="lower left")
save(fig, "fig_robustness")

# 6. Length bias + clustering ----------------------------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.2))
lb = CMP["length_bias"]
for m in ["weighted_jaccard", "cosine", "jaccard"]:
    line(a, lb["bin_labels"], lb["auc"][m], m, marker="o", markersize=4)
a.set(xlabel="length ratio of the pair (shorter / longer)", ylabel="ROC-AUC", title="Length bias")
a.legend(loc="lower right")
clu = E["clustering"]
ms = list(clu)
w = 0.2
for i, m in enumerate(ms):
    vals = [clu[m][k] for k in ("ari", "nmi", "purity")]
    b.bar(np.arange(3) + (i - 1.5) * w, vals, w * 0.92, color=STYLE[m][0], label=LABEL[m])
    for x, v in zip(np.arange(3) + (i - 1.5) * w, vals):
        b.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=6.5, color=INK, rotation=90)
b.set_xticks(range(3), ["Adjusted Rand", "NMI", "Purity"])
b.set(ylim=(0, 1.18), title="Spectral clustering vs true categories")
b.legend(ncol=2, loc="upper left", fontsize=7)
save(fig, "fig_length_clustering")

# 7. MinHash + LSH ---------------------------------------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.1))
pe = E["minhash"]["n_perm_error"]
a.plot(list(pe), [pe[k]["mae"] for k in pe], color=JAC, marker="o", lw=2.2)
a.set(xlabel="hash functions", ylabel="mean |estimate − exact|", title="MinHash estimation error")
l = E["minhash"]["lsh"]["b32_r4"]
b.plot(l["bin_centers"], l["theoretical"], color=INK, lw=2, label="theory 1 − (1 − sʳ)ᵇ")
emp = [(x, y) for x, y in zip(l["bin_centers"], l["empirical"]) if y is not None]
b.scatter(*zip(*emp), color=JAC, s=34, edgecolor="white", zorder=3, label="measured on BBC pairs")
b.set(xlabel="exact Jaccard of the pair", ylabel="P(candidate)", title="LSH, 32 bands × 4 rows")
b.legend(loc="center right")
save(fig, "fig_minhash")

print("figures:", sorted(p.name for p in OUT.glob("*.png")))
