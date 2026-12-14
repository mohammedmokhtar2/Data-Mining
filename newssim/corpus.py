"""Document representations and the search engine built on them.

All representations share **one vocabulary**, produced by a single
CountVectorizer fitted on the tokens from :func:`newssim.preprocessing.tokenize`:

=====================  ==========================================  ===========
representation         matrix                                      used by
=====================  ==========================================  ===========
set of words           ``binary``  (0/1 incidence matrix)          Jaccard
term frequencies       ``counts``                                  cosine-TF
TF-IDF vectors         ``tfidf``   (rows L2-normalised)            cosine
word 2-shingle sets    ``shingle_binary``                          Jaccard-2
MinHash signatures     ``signatures`` (n × 128)                    MinHash
=====================  ==========================================  ===========

Because column j means the same word in every matrix, a score can always be
explained term by term (which words were shared, which weighed most).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from .data import load_corpus
from .preprocessing import shingles, tokenize
from .similarity import MinHasher, cosine_to_corpus, jaccard_to_corpus


def _identity(tokens):
    """Analyzer that accepts already-tokenised documents."""
    return tokens


def _bigram_analyzer(tokens):
    return shingles(tokens, 2)


@dataclass
class Query:
    """A user text turned into every representation the corpus uses."""

    text: str
    tokens: list[str]
    terms: set[str]
    counts: sparse.csr_matrix
    binary: sparse.csr_matrix
    tfidf: sparse.csr_matrix
    out_of_vocabulary: list[str] = field(default_factory=list)


# Short descriptions reused by the API, the dashboard and the report.
MEASURES = {
    "jaccard": "Jaccard on word sets: |A∩B| / |A∪B|",
    "cosine": "Cosine on TF-IDF vectors",
    "cosine_sublinear": "Cosine on TF-IDF with log-scaled TF (1 + log tf)",
    "cosine_tf": "Cosine on raw term-frequency vectors",
    "ochiai": "Cosine on binary vectors (Ochiai): |A∩B| / √(|A|·|B|)",
    "weighted_jaccard": "Weighted Jaccard on TF-IDF: Σmin / Σmax",
    "shingle_jaccard": "Jaccard on word 2-shingle sets",
    "minhash": "MinHash estimate of Jaccard (128 permutations)",
}


class Corpus:
    """The cleaned dataset plus all of its representations."""

    def __init__(self, df: pd.DataFrame | None = None, n_perm: int = 128):
        if df is None:
            df, self.cleaning = load_corpus()
        else:
            self.cleaning = None
        self.df = df
        self.labels = df["category"].to_numpy()
        self.categories = sorted(df["category"].unique())

        # --- set + vector representations on one shared vocabulary -------
        self.vectorizer = CountVectorizer(analyzer=_identity)
        self.counts = self.vectorizer.fit_transform(df["tokens"]).tocsr()
        self.vocab = self.vectorizer.get_feature_names_out()
        self.binary = (self.counts > 0).astype(np.float32).tocsr()
        self.set_sizes = np.asarray(self.binary.sum(axis=1)).ravel()

        # smooth_idf: idf(t) = ln((1+n)/(1+df(t))) + 1 ; rows L2-normalised
        self.tfidf_transformer = TfidfTransformer(norm="l2", smooth_idf=True)
        self.tfidf = self.tfidf_transformer.fit_transform(self.counts).tocsr()
        self.idf = self.tfidf_transformer.idf_

        self.minhasher = MinHasher(n_perm=n_perm)

    # Built on first use: only the evaluation and the Compare page need them.
    @cached_property
    def shingle_vectorizer(self) -> CountVectorizer:
        return CountVectorizer(analyzer=_bigram_analyzer, binary=True)

    @cached_property
    def shingle_binary(self) -> sparse.csr_matrix:
        return self.shingle_vectorizer.fit_transform(self.df["tokens"]).astype(np.float32).tocsr()

    @cached_property
    def sublinear_transformer(self) -> TfidfTransformer:
        return TfidfTransformer(norm="l2", smooth_idf=True, sublinear_tf=True).fit(self.counts)

    @cached_property
    def tfidf_sublinear(self) -> sparse.csr_matrix:
        """TF-IDF with tf replaced by 1 + log(tf): damps words repeated many times."""
        return self.sublinear_transformer.transform(self.counts).tocsr()

    @cached_property
    def tf_normalised(self) -> sparse.csr_matrix:
        """Raw counts with L2-normalised rows (cosine-TF baseline)."""
        norms = np.sqrt(np.asarray(self.counts.multiply(self.counts).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        return (sparse.diags(1.0 / norms) @ self.counts.astype(np.float64)).tocsr()

    @cached_property
    def signatures(self) -> np.ndarray:
        return self.minhasher.signatures(self.df["tokens"])

    def __len__(self) -> int:
        return len(self.df)

    # ------------------------------------------------------------------
    def make_query(self, text: str | None = None, tokens: list[str] | None = None) -> Query:
        """Process a query with exactly the same steps as the corpus."""
        if tokens is None:
            tokens = tokenize(text or "")
        counts = self.vectorizer.transform([tokens]).tocsr()
        binary = (counts > 0).astype(np.float32)
        tfidf = self.tfidf_transformer.transform(counts).tocsr()
        terms = set(tokens)
        vocab_index = self.vectorizer.vocabulary_
        oov = sorted(t for t in terms if t not in vocab_index)
        return Query(text or " ".join(tokens), tokens, terms, counts, binary, tfidf, oov)

    def query_scores(self, q: Query, measure: str = "cosine") -> np.ndarray:
        """Similarity of a query to every document under one measure."""
        if measure == "jaccard":
            return jaccard_to_corpus(q.binary, len(q.terms), self.binary, self.set_sizes)
        if measure == "cosine":
            return cosine_to_corpus(q.tfidf, self.tfidf)
        if measure == "cosine_sublinear":
            return cosine_to_corpus(self.sublinear_transformer.transform(q.counts), self.tfidf_sublinear)
        if measure == "cosine_tf":
            return cosine_to_corpus(q.counts.astype(np.float64), self.tf_normalised)
        if measure == "ochiai":
            inter = np.asarray(self.binary @ q.binary.T.toarray()).ravel()
            den = np.sqrt(self.set_sizes * len(q.terms))
            return np.divide(inter, den, out=np.zeros_like(inter), where=den > 0)
        if measure == "shingle_jaccard":
            matrix = self.shingle_binary  # fits the shingle vocabulary on first use
            qs = shingles(q.tokens, 2)
            qb = (self.shingle_vectorizer.transform([q.tokens]) > 0).astype(np.float32)
            sizes = np.asarray(self.shingle_binary.sum(axis=1)).ravel()
            return jaccard_to_corpus(qb, len(set(qs)), matrix, sizes)
        if measure == "weighted_jaccard":
            qv = q.tfidf.toarray().ravel()
            cols = np.flatnonzero(qv)
            sub = self.tfidf[:, cols].toarray()
            mins = np.minimum(sub, qv[cols][None, :]).sum(axis=1)
            maxs = qv.sum() + np.asarray(self.tfidf.sum(axis=1)).ravel() - mins
            return np.divide(mins, maxs, out=np.zeros_like(mins), where=maxs > 0)
        if measure == "minhash":
            sig = self.minhasher.signature(q.tokens)
            return self.minhasher.estimate_to_corpus(sig, self.signatures)
        raise ValueError(f"unknown measure {measure!r}; choose from {list(MEASURES)}")

    def search(self, q: Query, measure: str = "cosine", top_k: int = 10,
               exclude: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Indices and scores of the top-k documents, best first.

        Ties are broken by document id (stable sort), so results are
        deterministic and repeatable.
        """
        scores = self.query_scores(q, measure).astype(float)
        if exclude is not None:
            scores[exclude] = -np.inf
        order = np.argsort(-scores, kind="stable")[:top_k]
        return order, scores[order]

    # ------------------------------------------------------------------
    def explain_jaccard(self, q: Query, doc: int) -> dict:
        """Set breakdown behind a Jaccard score."""
        doc_terms = set(self.df.at[doc, "tokens"])
        shared = q.terms & doc_terms
        return {
            "shared": sorted(shared, key=lambda t: -self.idf_of(t)),
            "n_shared": len(shared),
            "n_union": len(q.terms | doc_terms),
            "n_query": len(q.terms),
            "n_doc": len(doc_terms),
        }

    def explain_cosine(self, q: Query, doc: int, top: int = 12) -> list[dict]:
        """Terms that contribute most to a cosine score (q_t · d_t)."""
        qv = q.tfidf
        dv = self.tfidf[doc]
        prod = qv.multiply(dv).tocoo()
        if prod.nnz == 0:
            return []
        order = np.argsort(-prod.data)[:top]
        total = prod.data.sum()
        return [
            {"term": self.vocab[prod.col[i]], "contribution": float(prod.data[i]),
             "share": float(prod.data[i] / total)}
            for i in order
        ]

    def pair_scores(self, a: Query, b: Query) -> dict[str, float]:
        """Every measure between two processed texts (the Compare page)."""
        from .similarity import cosine, jaccard, ochiai, weighted_jaccard
        sub = self.sublinear_transformer
        sa, sb = set(shingles(a.tokens, 2)), set(shingles(b.tokens, 2))
        return {
            "jaccard": jaccard(a.terms, b.terms),
            "cosine": cosine(a.tfidf.toarray(), b.tfidf.toarray()),
            "cosine_sublinear": cosine(sub.transform(a.counts).toarray(), sub.transform(b.counts).toarray()),
            "cosine_tf": cosine(a.counts.toarray(), b.counts.toarray()),
            "ochiai": ochiai(a.terms, b.terms),
            "weighted_jaccard": weighted_jaccard(a.tfidf.toarray(), b.tfidf.toarray()),
            "shingle_jaccard": jaccard(sa, sb),
            "minhash": self.minhasher.estimate(self.minhasher.signature(a.tokens),
                                               self.minhasher.signature(b.tokens)),
        }

    def idf_of(self, term: str) -> float:
        idx = self.vectorizer.vocabulary_.get(term)
        return float(self.idf[idx]) if idx is not None else 0.0
