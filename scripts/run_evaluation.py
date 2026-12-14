"""Run the full NewsSim evaluation and write results/evaluation.json.

    python scripts/run_evaluation.py            # everything (~2-4 min)
    python scripts/run_evaluation.py --fast     # skip t-SNE and clustering

Sections of the output
    dataset        cleaning report, category counts, length statistics
    measures       per-measure retrieval quality, score behaviour, timing
    comparison     Jaccard vs cosine: correlation, rank agreement, disagreements
    consistency    robustness of each measure to query length, deletion, noise
    minhash        MinHash accuracy and LSH candidate behaviour
    clustering     spectral clustering on each similarity matrix
    example        the original Manchester United query, both measures
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from newssim import Corpus, jaccard  # noqa: E402
from newssim import evaluation as ev  # noqa: E402
from newssim.similarity import (MinHasher, lsh_candidate_pairs, pairwise_cosine,  # noqa: E402
                                pairwise_jaccard, pairwise_ochiai, pairwise_weighted_jaccard)

RESULTS = ROOT / "results"
MAIN = ("jaccard", "cosine")
EXAMPLE_QUERY = ("Manchester United won an important football match after scoring three goals "
                 "against Liverpool. The team played very well and fans celebrated the victory.")


def log(msg: str, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.1f}s] {msg}", flush=True)


def clean(obj):
    """Make numpy objects JSON-serialisable and drop private keys."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float):
        return round(obj, 6)
    return obj


def build_matrices(c: Corpus) -> tuple[dict, dict]:
    mats, build_time = {}, {}
    builders = {
        "jaccard": lambda: pairwise_jaccard(c.binary),
        "cosine": lambda: pairwise_cosine(c.tfidf),
        "cosine_sublinear": lambda: pairwise_cosine(c.tfidf_sublinear),
        "cosine_tf": lambda: pairwise_cosine(c.counts.astype(np.float32)),
        "ochiai": lambda: pairwise_ochiai(c.binary),
        "weighted_jaccard": lambda: pairwise_weighted_jaccard(c.tfidf),
        "shingle_jaccard": lambda: pairwise_jaccard(c.shingle_binary),
        "minhash": lambda: MinHasher.pairwise(c.signatures),
    }
    for name, fn in builders.items():
        t = time.perf_counter()
        mats[name] = fn()
        build_time[name] = time.perf_counter() - t
        log(f"built {name} matrix in {build_time[name]:.2f}s")
    return mats, build_time


def query_timing(c: Corpus, n: int = 40) -> dict:
    """Average time to score one query against the whole corpus."""
    rng = np.random.default_rng(1)
    docs = rng.choice(len(c), n, replace=False)
    queries = [c.make_query(tokens=c.df.at[d, "tokens"]) for d in docs]
    out = {}
    for m in ("jaccard", "cosine", "cosine_sublinear", "cosine_tf", "ochiai", "weighted_jaccard", "shingle_jaccard", "minhash"):
        c.query_scores(queries[0], m)  # warm-up / lazy build
        t = time.perf_counter()
        for q in queries:
            c.query_scores(q, m)
        out[m] = (time.perf_counter() - t) / n * 1000
    # The v1 implementation: a Python loop over every article's word set
    sets = [set(t) for t in c.df["tokens"]]
    t = time.perf_counter()
    for q in queries[:10]:
        [jaccard(q.terms, s) for s in sets]
    out["jaccard_python_loop_v1"] = (time.perf_counter() - t) / 10 * 1000
    return out


def consistency_experiments(c: Corpus, n_queries: int = 400, seed: int = 0) -> dict:
    """Robustness of each measure when the query is shortened, cut or polluted."""
    rng = np.random.default_rng(seed)
    docs = rng.choice(len(c), n_queries, replace=False)
    labels = c.labels
    measures = ("jaccard", "cosine", "weighted_jaccard", "cosine_sublinear")
    vocab_tokens = np.concatenate(c.df["tokens"].map(np.array).to_numpy())  # corpus word distribution

    def top(q, m, exclude, k=10):
        return c.search(q, m, top_k=k, exclude=exclude)[0]

    # (a) query length: only the first n tokens of an article
    lengths = [5, 10, 20, 40, 80, 160]
    qlen = {m: [] for m in measures}
    for n in lengths + ["full"]:
        for m in measures:
            hits = []
            for d in docs:
                toks = c.df.at[d, "tokens"]
                q = c.make_query(tokens=toks if n == "full" else toks[:n])
                hits.append((labels[top(q, m, d, 5)] == labels[d]).mean())
            qlen[m].append(float(np.mean(hits)))
    log("query-length experiment done")

    # (b) deletion and (c) replacement noise: is the article still found, are neighbours stable?
    levels = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
    out = {"lengths": lengths + ["full"], "query_length_p5": qlen, "noise_levels": levels}
    clean_top = {m: {d: top(c.make_query(tokens=c.df.at[d, "tokens"]), m, d) for d in docs} for m in measures}
    for kind in ("deletion", "replacement"):
        self_hit = {m: [] for m in measures}
        stability = {m: [] for m in measures}
        for p in levels:
            per_m = {m: ([], []) for m in measures}
            for d in docs:
                toks = list(c.df.at[d, "tokens"])
                keep = rng.random(len(toks)) >= p
                if kind == "deletion":
                    noisy = [t for t, k in zip(toks, keep) if k] or toks[:1]
                else:
                    noisy = [t if k else str(rng.choice(vocab_tokens)) for t, k in zip(toks, keep)]
                q = c.make_query(tokens=noisy)
                for m in measures:
                    order = c.search(q, m, top_k=11)[0]
                    per_m[m][0].append(order[0] == d)
                    others = [o for o in order if o != d][:10]
                    per_m[m][1].append(len(set(others) & set(clean_top[m][d])) / 10)
            for m in measures:
                self_hit[m].append(float(np.mean(per_m[m][0])))
                stability[m].append(float(np.mean(per_m[m][1])))
        out[kind] = {"self_retrieval": self_hit, "top10_stability": stability}
        log(f"{kind} experiment done")
    return out


def length_bias(c: Corpus, mats: dict, same: np.ndarray) -> dict:
    """Does a measure punish pairs of very different length?

    For sets, J(A,B) ≤ min(|A|,|B|) / max(|A|,|B|): a 100-word and a 400-word
    article can never score above 0.25, even if one is contained in the other.
    """
    sizes = c.set_sizes.astype(float)
    i, j = np.triu_indices(len(c), k=1)
    ratio = np.minimum(sizes[i], sizes[j]) / np.maximum(sizes[i], sizes[j])
    edges = [0, 0.2, 0.4, 0.6, 0.8, 1.0001]
    bins = np.digitize(ratio, edges) - 1
    out = {"bin_labels": ["0–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1"],
           "pairs_per_bin": np.bincount(bins, minlength=5).tolist(), "auc": {}, "mean_same": {}}
    for m in MAIN + ("weighted_jaccard",):
        v = ev.upper(mats[m])
        out["auc"][m] = [ev.roc_auc_score(same[bins == b], v[bins == b]) if same[bins == b].any() else None
                         for b in range(5)]
        out["mean_same"][m] = [float(v[(bins == b) & same].mean()) for b in range(5)]
    # hubness: how often each article appears in other articles' top-10, vs its length
    out["hub_length_spearman"] = {}
    for m in MAIN:
        order = ev.rankings(mats[m])[:, :10]
        occurrences = np.bincount(order.ravel(), minlength=len(c))
        out["hub_length_spearman"][m] = float(ev.stats.spearmanr(occurrences, sizes)[0])
    return out


def disagreements(c: Corpus, mats: dict, n: int = 4) -> dict:
    """Pairs where the two measures disagree most (by percentile rank)."""
    J, C = ev.upper(mats["jaccard"]), ev.upper(mats["cosine"])
    pj = ev.stats.rankdata(J) / len(J)
    pc = ev.stats.rankdata(C) / len(C)
    i, j = np.triu_indices(len(c), k=1)

    def describe(k):
        a, b = int(i[k]), int(j[k])
        sa, sb = set(c.df.at[a, "tokens"]), set(c.df.at[b, "tokens"])
        qa = c.make_query(tokens=c.df.at[a, "tokens"])
        top_terms = [t["term"] for t in c.explain_cosine(qa, b, top=6)]
        return {"a": a, "b": b, "cat_a": c.labels[a], "cat_b": c.labels[b],
                "title_a": c.df.at[a, "title"], "title_b": c.df.at[b, "title"],
                "jaccard": float(J[k]), "cosine": float(C[k]),
                "jaccard_pct": float(pj[k]), "cosine_pct": float(pc[k]),
                "size_a": len(sa), "size_b": len(sb), "shared": len(sa & sb),
                "top_cosine_terms": top_terms}
    cos_high = np.argsort(-(pc - pj) * (pc > 0.999))[:n]
    jac_high = np.argsort(-(pj - pc) * (pj > 0.999))[:n]
    return {"cosine_high_jaccard_low": [describe(k) for k in cos_high],
            "jaccard_high_cosine_low": [describe(k) for k in jac_high]}


def minhash_section(c: Corpus, J: np.ndarray) -> dict:
    exact = ev.upper(J)
    big = MinHasher(n_perm=256, seed=11).signatures(c.df["tokens"])
    rng = np.random.default_rng(0)
    i, j = np.triu_indices(len(c), k=1)
    sample = rng.choice(len(exact), 300_000, replace=False)
    errors = {}
    for k in (16, 32, 64, 128, 256):
        est = (big[i[sample], :k] == big[j[sample], :k]).mean(axis=1)
        errors[k] = {"mae": float(np.abs(est - exact[sample]).mean()),
                     "rmse": float(np.sqrt(((est - exact[sample]) ** 2).mean()))}
    sigs = c.signatures
    lsh = {}
    edges = np.linspace(0, 1, 21)
    for bands in (32, 16):
        t = time.perf_counter()
        cand = lsh_candidate_pairs(sigs, bands)
        elapsed = time.perf_counter() - t
        is_cand = np.zeros(len(exact), dtype=bool)
        if cand:
            ca = np.array(sorted(cand))
            n = len(c)
            flat = ca[:, 0] * n - ca[:, 0] * (ca[:, 0] + 1) // 2 + (ca[:, 1] - ca[:, 0] - 1)
            is_cand[flat] = True
        rows = sigs.shape[1] // bands
        bin_idx = np.clip(np.digitize(exact, edges) - 1, 0, 19)
        empirical = [float(is_cand[bin_idx == b].mean()) if (bin_idx == b).any() else None for b in range(20)]
        centers = (edges[:-1] + edges[1:]) / 2
        lsh[f"b{bands}_r{rows}"] = {
            "bands": bands, "rows": rows, "threshold": (1 / bands) ** (1 / rows),
            "candidates": len(cand), "total_pairs": len(exact), "seconds": elapsed,
            "recall_j_ge_0_5": float(is_cand[exact >= 0.5].mean()) if (exact >= 0.5).any() else None,
            "pairs_j_ge_0_5": int((exact >= 0.5).sum()),
            "bin_centers": centers.round(3).tolist(), "empirical": empirical,
            "theoretical": (1 - (1 - centers ** rows) ** bands).round(5).tolist(),
        }
    return {"n_perm_error": errors, "lsh": lsh,
            "near_duplicates": {"jaccard_ge_0_5": int((exact >= 0.5).sum()),
                                "cosine_ge_0_8": int((ev.upper(pairwise_cosine(c.tfidf)) >= 0.8).sum())}}


def tsne_embeddings(mats: dict, seed: int = 42) -> dict:
    from sklearn.manifold import TSNE
    out = {}
    for m in MAIN:
        D = np.clip(1.0 - mats[m].astype(np.float64), 0, None)
        np.fill_diagonal(D, 0)
        xy = TSNE(n_components=2, metric="precomputed", init="random", perplexity=30,
                  random_state=seed).fit_transform(D)
        out[m] = xy.round(3).tolist()
        log(f"t-SNE for {m} done")
    return out


def main(fast: bool = False):
    RESULTS.mkdir(exist_ok=True)
    c = Corpus()
    log(f"corpus ready: {len(c)} articles, {c.binary.shape[1]} terms")
    labels, cats = c.labels, c.categories
    mats, build_time = build_matrices(c)
    same = ev.same_category_mask(labels)

    measures = {}
    for name, S in mats.items():
        r = ev.retrieval_metrics(S, labels)
        vals = ev.upper(S)
        sep = ev.separation(vals, same)
        r.update({"summary": ev.score_summary(vals), "separation": sep,
                  "map_ci": ev.bootstrap_ci(r["_ap"]), "build_seconds": build_time[name],
                  "category_means": ev.category_block_means(S, labels, cats)})
        measures[name] = r
        log(f"{name}: P@10={r['precision_at_k'][10]:.3f} MAP={r['map']:.3f} AUC={sep['auc']:.3f}")

    J, C = mats["jaccard"], mats["cosine"]
    jv, cv = ev.upper(J), ev.upper(C)
    rng = np.random.default_rng(0)
    samp = rng.choice(len(jv), 3000, replace=False)
    ti, tj = np.triu_indices(len(c), k=1)
    rank_corr = ev.per_query_rank_correlation(J, C)
    oj, oc = measures["jaccard"]["_order"], measures["cosine"]["_order"]
    comparison = {
        "correlation": ev.correlations(jv, cv),
        "correlation_same_category": ev.correlations(jv[same], cv[same]),
        "correlation_by_measure": {m: ev.correlations(ev.upper(S), cv, kendall_sample=20_000)
                                   for m, S in mats.items() if m != "cosine"},
        "hist2d": ev.hist2d(jv, cv),
        "scatter_sample": {"jaccard": jv[samp].round(5).tolist(), "cosine": cv[samp].round(5).tolist(),
                           "same": same[samp].tolist(), "a": ti[samp].tolist(), "b": tj[samp].tolist()},
        "topk_overlap": ev.topk_overlap(oj, oc),
        "rbo_mean": float(np.mean([ev.rbo(a, b) for a, b in zip(oj, oc)])),
        "per_query_spearman": {"mean": float(rank_corr.mean()), "median": float(np.median(rank_corr)),
                               "hist": np.histogram(rank_corr, bins=30, range=(0, 1))[0].tolist()},
        "ratio_cosine_to_jaccard": float(cv.mean() / jv.mean()),
        "paired_test_ap": ev.paired_test(measures["cosine"]["_ap"], measures["jaccard"]["_ap"]),
        "paired_test_p10": ev.paired_test(measures["cosine"]["_p10"], measures["jaccard"]["_p10"]),
        "disagreements": disagreements(c, mats),
        "length_bias": length_bias(c, mats, same),
    }
    log("comparison done")

    result = {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "dataset": {
            "cleaning": vars(c.cleaning), "categories": cats,
            "n_docs": len(c), "n_terms": int(c.binary.shape[1]),
            "n_shingles": int(c.shingle_binary.shape[1]),
            "words_per_article": ev.score_summary(c.df["n_words"].to_numpy().astype(float)),
            "terms_per_article": ev.score_summary(c.set_sizes.astype(float)),
            "terms_hist": np.histogram(c.set_sizes, bins=40)[0].tolist(),
            "terms_hist_edges": np.histogram(c.set_sizes, bins=40)[1].round(1).tolist(),
            "tfidf_density": float(c.tfidf.nnz / np.prod(c.tfidf.shape)),
        },
        "measures": measures,
        "query_timing_ms": query_timing(c),
        "comparison": comparison,
        "consistency": consistency_experiments(c),
        "minhash": minhash_section(c, J),
    }
    if not fast:
        result["clustering"] = {m: ev.clustering_agreement(mats[m], labels, len(cats))
                                for m in ("jaccard", "cosine", "weighted_jaccard", "cosine_sublinear")}
        log("clustering done")
        emb = tsne_embeddings(mats)
        (RESULTS / "embedding.json").write_text(json.dumps({
            "doc_id": list(range(len(c))), "category": labels.tolist(),
            "title": c.df["title"].tolist(), **emb}))

    q = c.make_query(EXAMPLE_QUERY)
    result["example"] = {"query": EXAMPLE_QUERY, "tokens": q.tokens, **{
        m: [{"doc": int(d), "category": labels[d], "title": c.df.at[d, "title"], "score": float(s)}
            for d, s in zip(*c.search(q, m, 10))] for m in MAIN}}

    (RESULTS / "evaluation.json").write_text(json.dumps(clean(result), indent=1, ensure_ascii=False))
    log(f"wrote {RESULTS / 'evaluation.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    main(ap.parse_args().fast)
