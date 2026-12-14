"""NewsSim web API (FastAPI) + static dashboard.

Run from the project root:

    uvicorn server.app:app --reload          # then open http://127.0.0.1:8000

Endpoints (all JSON, documented live at /docs):

    GET  /api/overview          dataset statistics and top terms per category
    POST /api/search            one query, Jaccard and cosine side by side
    POST /api/compare           two texts or two articles, every measure
    GET  /api/articles          browse / filter the corpus
    GET  /api/article/{id}      one article and its nearest neighbours
    GET  /api/evaluation        precomputed evaluation (scripts/run_evaluation.py)
    GET  /api/embedding         2-D t-SNE map of the corpus under each measure
"""

from __future__ import annotations

import json
import random
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query as Q
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from newssim import MEASURES, Corpus  # noqa: E402

STATIC = Path(__file__).parent / "static"
RESULTS = ROOT / "results"

app = FastAPI(title="NewsSim API", version="2.0",
              description="Document similarity on BBC News: Jaccard (sets) vs cosine (TF-IDF vectors).")

corpus = Corpus()  # built once at start-up (~1 s)
MAIN = ("cosine", "jaccard")


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class SearchRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=50_000)
    top_k: int = Field(10, ge=1, le=50)
    exclude_doc: int | None = None  # when the query *is* a corpus article


class DocRef(BaseModel):
    text: str | None = Field(None, max_length=50_000)
    doc_id: int | None = None

    @model_validator(mode="after")
    def one_of(self):
        if (self.text is None) == (self.doc_id is None):
            raise ValueError("give exactly one of 'text' or 'doc_id'")
        return self


class CompareRequest(BaseModel):
    a: DocRef
    b: DocRef


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def article_card(doc: int) -> dict:
    row = corpus.df.iloc[doc]
    return {"doc_id": int(doc), "title": row["title"], "category": row["category"],
            "n_words": int(row["n_words"]), "n_terms": int(row["n_unique"])}


def resolve(ref: DocRef):
    if ref.doc_id is not None:
        if not 0 <= ref.doc_id < len(corpus):
            raise HTTPException(404, f"no article {ref.doc_id}")
        row = corpus.df.iloc[ref.doc_id]
        return corpus.make_query(tokens=row["tokens"]), {**article_card(ref.doc_id), "text": row["text"]}
    q = corpus.make_query(ref.text)
    return q, {"doc_id": None, "title": "Your text", "category": None, "text": ref.text}


def histogram(values: np.ndarray, bins: int = 40) -> dict:
    hi = max(float(values.max()), 1e-6)
    counts, edges = np.histogram(values, bins=bins, range=(0, hi))
    return {"counts": counts.tolist(), "edges": edges.round(5).tolist()}


@lru_cache(maxsize=1)
def top_terms_by_category(n: int = 12) -> dict:
    out = {}
    for cat in corpus.categories:
        mean_w = np.asarray(corpus.tfidf[corpus.labels == cat].mean(axis=0)).ravel()
        idx = np.argsort(-mean_w)[:n]
        out[cat] = [{"term": corpus.vocab[i], "weight": round(float(mean_w[i]), 4)} for i in idx]
    return out


def load_json(name: str):
    path = RESULTS / name
    if not path.exists():
        raise HTTPException(503, f"{name} missing: run `python scripts/run_evaluation.py` first")
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


@app.get("/api/overview")
def overview():
    df = corpus.df
    clean = corpus.cleaning
    return {
        "n_docs": len(corpus), "n_terms": int(corpus.binary.shape[1]),
        "categories": corpus.categories,
        "category_counts": df["category"].value_counts().reindex(corpus.categories).astype(int).to_dict(),
        "raw_rows": clean.raw_rows, "duplicates_removed": clean.exact_duplicates,
        "missing_values": clean.missing_values,
        "words_per_article": {"mean": float(df["n_words"].mean()), "median": float(df["n_words"].median()),
                              "min": int(df["n_words"].min()), "max": int(df["n_words"].max())},
        "terms_per_article": {"mean": float(df["n_unique"].mean()), "median": float(df["n_unique"].median())},
        "terms_hist": histogram(df["n_unique"].to_numpy().astype(float), 40),
        "length_by_category": {c: df.loc[df["category"] == c, "n_unique"].astype(int).tolist()
                               for c in corpus.categories},
        "top_terms": top_terms_by_category(),
        "tfidf_density": float(corpus.tfidf.nnz / np.prod(corpus.tfidf.shape)),
        "measures": MEASURES,
    }


@app.post("/api/search")
def search(req: SearchRequest):
    t0 = time.perf_counter()
    q = corpus.make_query(req.text)
    if not q.tokens:
        raise HTTPException(422, "the text has no usable words after removing stop words")

    scores = {m: corpus.query_scores(q, m).astype(float) for m in MAIN}
    if req.exclude_doc is not None:
        for s in scores.values():
            s[req.exclude_doc] = -np.inf
    orders = {m: np.argsort(-scores[m], kind="stable") for m in MAIN}
    rank_of = {m: np.empty(len(corpus), dtype=int) for m in MAIN}
    for m in MAIN:
        rank_of[m][orders[m]] = np.arange(1, len(corpus) + 1)

    results = {}
    for m in MAIN:
        other = "jaccard" if m == "cosine" else "cosine"
        rows = []
        for rank, doc in enumerate(orders[m][: req.top_k], start=1):
            doc = int(doc)
            jx = corpus.explain_jaccard(q, doc)
            rows.append({**article_card(doc), "rank": rank, "score": float(scores[m][doc]),
                         "other_score": float(scores[other][doc]), "other_rank": int(rank_of[other][doc]),
                         "shared_terms": jx["shared"][:15], "n_shared": jx["n_shared"],
                         "n_union": jx["n_union"], "cosine_terms": corpus.explain_cosine(q, doc, 8)})
        cats = [r["category"] for r in rows]
        vote = {c: cats.count(c) for c in corpus.categories if c in cats}
        results[m] = {"results": rows, "predicted_category": max(vote, key=vote.get), "category_votes": vote}

    top_sets = {m: set(orders[m][: req.top_k].tolist()) for m in MAIN}
    valid = np.isfinite(scores["cosine"])
    agree = {
        "overlap": len(top_sets["cosine"] & top_sets["jaccard"]),
        "overlap_ratio": len(top_sets["cosine"] & top_sets["jaccard"]) / req.top_k,
        "spearman_all_docs": float(stats.spearmanr(scores["cosine"][valid], scores["jaccard"][valid])[0]),
        "pearson_all_docs": float(np.corrcoef(scores["cosine"][valid], scores["jaccard"][valid])[0, 1]),
    }
    return {
        "query": {"n_words": len(req.text.split()), "n_tokens": len(q.tokens), "n_terms": len(q.terms),
                  "tokens_preview": q.tokens[:60], "out_of_vocabulary": q.out_of_vocabulary[:30],
                  "n_oov": len(q.out_of_vocabulary)},
        "results": results, "agreement": agree,
        "distributions": {m: histogram(scores[m][valid]) for m in MAIN},
        "per_category_mean": {m: {c: float(scores[m][valid & (corpus.labels == c)].mean())
                                  for c in corpus.categories} for m in MAIN},
        "elapsed_ms": (time.perf_counter() - t0) * 1000,
    }


@app.post("/api/compare")
def compare(req: CompareRequest):
    qa, info_a = resolve(req.a)
    qb, info_b = resolve(req.b)
    if not qa.tokens or not qb.tokens:
        raise HTTPException(422, "both texts need at least one usable word")
    shared = qa.terms & qb.terms
    by_idf = lambda terms: sorted(terms, key=lambda t: -corpus.idf_of(t))  # noqa: E731
    prod = qa.tfidf.multiply(qb.tfidf).tocoo()
    contrib = sorted(({"term": corpus.vocab[c], "value": float(v)} for c, v in zip(prod.col, prod.data)),
                     key=lambda d: -d["value"])[:15]
    na, nb = len(qa.terms), len(qb.terms)
    return {
        "a": {**info_a, "n_terms": na}, "b": {**info_b, "n_terms": nb},
        "scores": corpus.pair_scores(qa, qb), "measures": MEASURES,
        "sets": {"only_a": na - len(shared), "only_b": nb - len(shared), "shared": len(shared),
                 "union": len(qa.terms | qb.terms), "jaccard_upper_bound": min(na, nb) / max(na, nb),
                 "shared_terms": by_idf(shared)[:40], "only_a_terms": by_idf(qa.terms - qb.terms)[:20],
                 "only_b_terms": by_idf(qb.terms - qa.terms)[:20]},
        "cosine_contributions": contrib,
    }


@app.get("/api/articles")
def articles(category: str | None = None, q: str | None = None,
             limit: int = Q(30, ge=1, le=200), offset: int = Q(0, ge=0)):
    df = corpus.df
    mask = np.ones(len(df), dtype=bool)
    if category:
        mask &= (df["category"] == category).to_numpy()
    if q:
        mask &= df["text"].str.contains(q.lower(), regex=False).to_numpy()
    ids = np.flatnonzero(mask)
    return {"total": int(len(ids)), "items": [article_card(i) for i in ids[offset:offset + limit]]}


@app.get("/api/article/{doc_id}")
def article(doc_id: int, k: int = Q(8, ge=1, le=30)):
    if not 0 <= doc_id < len(corpus):
        raise HTTPException(404, f"no article {doc_id}")
    row = corpus.df.iloc[doc_id]
    q = corpus.make_query(tokens=row["tokens"])
    neighbours = {}
    for m in MAIN:
        idx, sc = corpus.search(q, m, top_k=k, exclude=doc_id)
        neighbours[m] = [{**article_card(int(i)), "score": float(s)} for i, s in zip(idx, sc)]
    return {**article_card(doc_id), "text": row["text"], "neighbours": neighbours}


@app.get("/api/random")
def random_article(category: str | None = None):
    pool = np.flatnonzero(corpus.labels == category) if category else np.arange(len(corpus))
    if len(pool) == 0:
        raise HTTPException(404, "unknown category")
    doc = int(random.choice(pool))
    return {**article_card(doc), "text": corpus.df.at[doc, "text"]}


@app.get("/api/evaluation")
def evaluation():
    return load_json("evaluation.json")


@app.get("/api/embedding")
def embedding():
    return load_json("embedding.json")


# ---------------------------------------------------------------------------
# Static dashboard
# ---------------------------------------------------------------------------

try:  # Plotly.js ships inside the `plotly` Python package: no CDN needed
    import plotly
    PLOTLY_JS = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
except ImportError:  # pragma: no cover
    PLOTLY_JS = None


@app.get("/vendor/plotly.min.js", include_in_schema=False)
def plotly_js():
    if not PLOTLY_JS or not PLOTLY_JS.exists():
        raise HTTPException(404, "pip install plotly")
    return FileResponse(PLOTLY_JS, media_type="application/javascript")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
