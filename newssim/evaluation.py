"""Evaluation of similarity measures.

The dataset has no human similarity judgements, so we use the category label
as weak ground truth: two articles from the same category (e.g. both "sport")
count as *relevant* to each other. This is standard practice for evaluating
document similarity on labelled corpora. On top of it we measure how the two
measures behave relative to each other (score comparison) and how stable each
one is (consistency).

Every function takes an n × n similarity matrix ``S`` (or two of them) and
the label vector, and returns plain numbers/lists, ready for JSON.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (adjusted_rand_score, confusion_matrix,
                             normalized_mutual_info_score, roc_auc_score)

# ---------------------------------------------------------------------------
# 1. Retrieval quality (leave-one-out: every article is a query once)
# ---------------------------------------------------------------------------


def rankings(S: np.ndarray) -> np.ndarray:
    """For every query row, the other documents ordered best-first (self excluded)."""
    S = S.astype(np.float64, copy=True)
    np.fill_diagonal(S, -np.inf)
    order = np.argsort(-S, axis=1, kind="stable")
    return order[:, :-1]  # the last column is the query itself (-inf)


def retrieval_metrics(S: np.ndarray, labels: np.ndarray, ks=(1, 5, 10, 20, 50)) -> dict:
    """Precision@k, MAP, MRR, nDCG@10 and k-NN accuracy, averaged over all queries."""
    order = rankings(S)
    rel = labels[order] == labels[:, None]  # rel[q, r]: is the r-th result relevant?
    n_rel = rel.sum(axis=1)
    ranks = np.arange(1, rel.shape[1] + 1)

    precision_curve = (np.cumsum(rel, axis=1)[:, :50] / ranks[:50]).mean(axis=0)
    p_at = {k: float(rel[:, :k].mean()) for k in ks}

    # Average precision over the full ranking
    prec_at_hits = np.cumsum(rel, axis=1) / ranks
    ap = (prec_at_hits * rel).sum(axis=1) / np.maximum(n_rel, 1)

    first_hit = rel.argmax(axis=1)
    rr = 1.0 / (first_hit + 1)

    gains = rel[:, :10] / np.log2(np.arange(2, 12))
    ideal = (1 / np.log2(np.arange(2, 12))).sum()  # every class has > 10 members
    ndcg = gains.sum(axis=1) / ideal

    # 10-NN majority vote = "which category is this article?"
    knn_pred = np.array([_majority(labels[row[:10]]) for row in order])
    cats = sorted(set(labels))

    return {
        "precision_at_k": p_at,
        "precision_curve": precision_curve.round(5).tolist(),
        "map": float(ap.mean()),
        "mrr": float(rr.mean()),
        "ndcg_at_10": float(ndcg.mean()),
        "knn_accuracy": float((knn_pred == labels).mean()),
        "knn_confusion": confusion_matrix(labels, knn_pred, labels=cats).tolist(),
        "p10_by_category": {c: float(rel[labels == c, :10].mean()) for c in cats},
        "_ap": ap, "_p10": rel[:, :10].mean(axis=1), "_order": order,
    }


def _majority(values: np.ndarray):
    vals, counts = np.unique(values, return_counts=True)
    return vals[np.argmax(counts)]


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap confidence interval of a mean."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_test(a: np.ndarray, b: np.ndarray) -> dict:
    """Wilcoxon signed-rank test on per-query scores of two measures."""
    res = stats.wilcoxon(a, b, zero_method="wilcox")
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue),
            "mean_difference": float((a - b).mean()),
            "a_better": int((a > b).sum()), "b_better": int((b > a).sum()), "ties": int((a == b).sum())}


# ---------------------------------------------------------------------------
# 2. Score behaviour
# ---------------------------------------------------------------------------


def upper(S: np.ndarray) -> np.ndarray:
    """All distinct pairs (i < j) as a flat vector."""
    i, j = np.triu_indices(S.shape[0], k=1)
    return S[i, j]


def same_category_mask(labels: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(len(labels), k=1)
    return labels[i] == labels[j]


def score_summary(values: np.ndarray) -> dict:
    return {
        "mean": float(values.mean()), "median": float(np.median(values)),
        "std": float(values.std()), "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)), "max": float(values.max()),
        "share_zero": float((values == 0).mean()),
    }


def separation(values: np.ndarray, same: np.ndarray, bins: int = 60) -> dict:
    """How well a score separates same-category from different-category pairs.

    ROC-AUC = probability that a random same-category pair scores higher than
    a random different-category pair. Cohen's d = standardised mean gap.
    Histograms use the same bins for both groups so they can be overlaid.
    """
    a, b = values[same], values[~same]
    pooled = np.sqrt((a.var() + b.var()) / 2)
    hi = float(np.percentile(values, 99.9))
    edges = np.linspace(0, hi, bins + 1)
    return {
        "auc": float(roc_auc_score(same, values)),
        "cohens_d": float((a.mean() - b.mean()) / pooled) if pooled else 0.0,
        "mean_same": float(a.mean()), "mean_diff": float(b.mean()),
        "hist_edges": edges.round(6).tolist(),
        "hist_same": np.histogram(a, edges, density=True)[0].round(5).tolist(),
        "hist_diff": np.histogram(b, edges, density=True)[0].round(5).tolist(),
    }


def category_block_means(S: np.ndarray, labels: np.ndarray, cats: list[str]) -> list[list[float]]:
    """Mean similarity between every pair of categories (diagonal pairs i = j excluded)."""
    S = S.astype(np.float64, copy=True)
    np.fill_diagonal(S, np.nan)
    out = []
    for a in cats:
        row = []
        for b in cats:
            row.append(float(np.nanmean(S[np.ix_(labels == a, labels == b)])))
        out.append(row)
    return out


def correlations(x: np.ndarray, y: np.ndarray, kendall_sample: int = 100_000, seed: int = 0) -> dict:
    """Agreement of two score vectors over the same pairs."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=min(kendall_sample, len(x)), replace=False)
    return {
        "pearson": float(stats.pearsonr(x, y)[0]),
        "spearman": float(stats.spearmanr(x, y)[0]),
        "kendall": float(stats.kendalltau(x[idx], y[idx])[0]),
    }


def hist2d(x: np.ndarray, y: np.ndarray, bins: int = 60) -> dict:
    xe = np.linspace(0, np.percentile(x, 99.9), bins + 1)
    ye = np.linspace(0, np.percentile(y, 99.9), bins + 1)
    h, _, _ = np.histogram2d(x, y, bins=[xe, ye])
    return {"x_edges": xe.round(6).tolist(), "y_edges": ye.round(6).tolist(), "counts": h.astype(int).tolist()}


# ---------------------------------------------------------------------------
# 3. Consistency between the two measures (do they rank alike?)
# ---------------------------------------------------------------------------


def topk_overlap(order_a: np.ndarray, order_b: np.ndarray, ks=(1, 5, 10, 20, 50)) -> dict:
    """Mean |top-k(A) ∩ top-k(B)| / k over all queries."""
    out = {}
    for k in ks:
        inter = [len(set(a[:k]) & set(b[:k])) for a, b in zip(order_a, order_b)]
        out[k] = float(np.mean(inter) / k)
    return out


def rbo(a, b, p: float = 0.9, depth: int = 50) -> float:
    """Rank-biased overlap (Webber et al., 2010): top-weighted list agreement in [0, 1]."""
    seen_a, seen_b, overlap, score = set(), set(), 0, 0.0
    for d in range(1, depth + 1):
        x, y = a[d - 1], b[d - 1]
        if x == y:
            overlap += 1
        else:
            overlap += (x in seen_b) + (y in seen_a)
        seen_a.add(x)
        seen_b.add(y)
        score += p ** (d - 1) * overlap / d
    return float((1 - p) * score / (1 - p ** depth))


def per_query_rank_correlation(S1: np.ndarray, S2: np.ndarray) -> np.ndarray:
    """Spearman correlation of the full rankings each measure gives every query."""
    def row_ranks(S):
        S = S.astype(np.float64, copy=True)
        np.fill_diagonal(S, np.nan)
        return np.apply_along_axis(lambda r: stats.rankdata(r[~np.isnan(r)]), 1, S)
    r1, r2 = row_ranks(S1), row_ranks(S2)
    r1 -= r1.mean(axis=1, keepdims=True)
    r2 -= r2.mean(axis=1, keepdims=True)
    return (r1 * r2).sum(axis=1) / np.sqrt((r1 ** 2).sum(axis=1) * (r2 ** 2).sum(axis=1))


# ---------------------------------------------------------------------------
# 4. Clustering: does each measure recover the five categories?
# ---------------------------------------------------------------------------


def clustering_agreement(S: np.ndarray, labels: np.ndarray, n_clusters: int, seed: int = 0) -> dict:
    from sklearn.cluster import SpectralClustering
    model = SpectralClustering(n_clusters=n_clusters, affinity="precomputed",
                               random_state=seed, assign_labels="cluster_qr")
    pred = model.fit_predict(np.clip(S, 0, None).astype(np.float64))
    purity = sum(np.bincount(np.unique(labels, return_inverse=True)[1][pred == c]).max()
                 for c in np.unique(pred)) / len(labels)
    return {"ari": float(adjusted_rand_score(labels, pred)),
            "nmi": float(normalized_mutual_info_score(labels, pred)),
            "purity": float(purity)}
