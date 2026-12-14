"""Similarity measures: Jaccard (set-based) and cosine (vector-based), plus variants.

Every measure exists in two forms:

* a readable reference version on two documents (``jaccard``, ``cosine``),
  which matches the textbook formula line by line, and
* a vectorised version that scores one query against the whole corpus, or
  every pair of documents at once, using sparse matrix algebra.

The unit tests check that both forms give identical numbers.
"""

from __future__ import annotations

import zlib
from collections import defaultdict
from typing import Iterable

import numpy as np
from scipy import sparse
import scipy.sparse.linalg  # noqa: F401  (makes sparse.linalg available)

# ---------------------------------------------------------------------------
# Reference formulas on two documents
# ---------------------------------------------------------------------------


def jaccard(a: set, b: set) -> float:
    """J(A, B) = |A ∩ B| / |A ∪ B|  (0 when both sets are empty)."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def cosine(u: np.ndarray, v: np.ndarray) -> float:
    """cos(u, v) = (u · v) / (‖u‖ ‖v‖)  (0 when either vector is all zeros)."""
    u = np.asarray(u, dtype=float).ravel()
    v = np.asarray(v, dtype=float).ravel()
    denom = np.linalg.norm(u) * np.linalg.norm(v)
    return float(u @ v / denom) if denom else 0.0


def weighted_jaccard(u: np.ndarray, v: np.ndarray) -> float:
    """Generalised (Ruzicka) Jaccard: Σ min(u_i, v_i) / Σ max(u_i, v_i).

    Equals plain Jaccard when u and v are 0/1 vectors, so it is the natural
    bridge between the set view and the weighted-vector view.
    """
    u = np.asarray(u, dtype=float).ravel()
    v = np.asarray(v, dtype=float).ravel()
    den = np.maximum(u, v).sum()
    return float(np.minimum(u, v).sum() / den) if den else 0.0


def ochiai(a: set, b: set) -> float:
    """Cosine on binary vectors: |A ∩ B| / sqrt(|A|·|B|).  Always ≥ Jaccard."""
    den = np.sqrt(len(a) * len(b))
    return len(a & b) / den if den else 0.0


# ---------------------------------------------------------------------------
# One query against the whole corpus
# ---------------------------------------------------------------------------


def jaccard_to_corpus(query_binary: sparse.spmatrix, query_size: int,
                      corpus_binary: sparse.csr_matrix, corpus_sizes: np.ndarray) -> np.ndarray:
    """Jaccard of one query set against every document set.

    ``|A ∩ B|`` for all documents is a single sparse product (binary matrix ×
    binary query vector); ``|A ∪ B| = |A| + |B| − |A ∩ B|``.

    ``query_size`` must count *all* distinct query terms, including terms
    that never occur in the corpus: they are not in the vocabulary, so they
    cannot be in an intersection, but they still enlarge the union.
    """
    inter = np.asarray(corpus_binary @ query_binary.T.toarray()).ravel()
    union = corpus_sizes + query_size - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = np.where(union > 0, inter / union, 0.0)
    return scores


def cosine_to_corpus(query_vec: sparse.spmatrix, corpus_matrix: sparse.csr_matrix) -> np.ndarray:
    """Cosine of one query vector against every document vector.

    Rows of ``corpus_matrix`` are L2-normalised (TfidfTransformer does this),
    so cosine reduces to a dot product; the query is normalised here.
    """
    norm = sparse.linalg.norm(query_vec)
    if norm == 0:
        return np.zeros(corpus_matrix.shape[0])
    return np.asarray(corpus_matrix @ (query_vec / norm).T.toarray()).ravel()


# ---------------------------------------------------------------------------
# All pairs at once (used by the evaluation)
# ---------------------------------------------------------------------------


def pairwise_jaccard(binary: sparse.csr_matrix) -> np.ndarray:
    """n × n Jaccard matrix from a binary document-term matrix.

    B·Bᵀ gives every intersection size in one product, set sizes are row sums.
    """
    binary = binary.astype(np.float32)
    inter = (binary @ binary.T).toarray()
    sizes = np.asarray(binary.sum(axis=1)).ravel()
    union = sizes[:, None] + sizes[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(union > 0, inter / union, 0.0)
    return out.astype(np.float32)


def pairwise_cosine(matrix: sparse.csr_matrix) -> np.ndarray:
    """n × n cosine matrix (rows are L2-normalised first)."""
    norms = sparse.linalg.norm(matrix, axis=1)
    norms[norms == 0] = 1.0
    normed = sparse.diags(1.0 / norms) @ matrix
    return (normed @ normed.T).toarray().astype(np.float32)


def pairwise_ochiai(binary: sparse.csr_matrix) -> np.ndarray:
    return pairwise_cosine(binary.astype(np.float32))


def pairwise_weighted_jaccard(matrix: sparse.csr_matrix) -> np.ndarray:
    """n × n weighted Jaccard on non-negative weights.

    Uses Σmax = Σu + Σv − Σmin, so only the shared terms of each document are
    visited: for document i we take the columns of its terms and compare.
    """
    matrix = sparse.csr_matrix(matrix, dtype=np.float32)
    csc = matrix.tocsc()
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    n = matrix.shape[0]
    out = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        start, end = matrix.indptr[i], matrix.indptr[i + 1]
        cols, vals = matrix.indices[start:end], matrix.data[start:end]
        if len(cols) == 0:
            continue
        sub = csc[:, cols].toarray()
        mins = np.minimum(sub, vals[None, :]).sum(axis=1)
        maxs = totals[i] + totals - mins
        out[i] = np.where(maxs > 0, mins / maxs, 0.0)
    return out


# ---------------------------------------------------------------------------
# MinHash + LSH: approximate Jaccard at scale
# ---------------------------------------------------------------------------

_MERSENNE = (1 << 31) - 1


def _term_hash(term: str) -> int:
    return zlib.crc32(term.encode("utf-8")) & 0x7FFFFFFF


class MinHasher:
    """MinHash signatures (Broder, 1997).

    For a random hash h, P[min h(A) = min h(B)] = J(A, B). With ``n_perm``
    independent hashes h_k(x) = (a_k·x + b_k) mod p, the fraction of equal
    signature positions is an unbiased estimate of Jaccard whose standard
    error is about sqrt(J(1−J)/n_perm).
    """

    def __init__(self, n_perm: int = 128, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.n_perm = n_perm
        self.a = rng.integers(1, _MERSENNE, size=n_perm, dtype=np.int64)
        self.b = rng.integers(0, _MERSENNE, size=n_perm, dtype=np.int64)

    def signature(self, terms: Iterable[str]) -> np.ndarray:
        ids = np.fromiter((_term_hash(t) for t in set(terms)), dtype=np.int64)
        if ids.size == 0:
            return np.full(self.n_perm, _MERSENNE, dtype=np.int64)
        # (a·x + b) mod p, computed in two halves so the product fits in int64
        hashed = (self.a[:, None] * (ids[None, :] >> 16) % _MERSENNE * 65536
                  + self.a[:, None] * (ids[None, :] & 0xFFFF) + self.b[:, None]) % _MERSENNE
        return hashed.min(axis=1)

    def signatures(self, documents: Iterable[Iterable[str]]) -> np.ndarray:
        return np.vstack([self.signature(d) for d in documents])

    @staticmethod
    def estimate(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        return float(np.mean(sig_a == sig_b))

    @staticmethod
    def estimate_to_corpus(sig: np.ndarray, corpus_sigs: np.ndarray) -> np.ndarray:
        return (corpus_sigs == sig[None, :]).mean(axis=1)

    @staticmethod
    def pairwise(sigs: np.ndarray, block: int = 256) -> np.ndarray:
        n = sigs.shape[0]
        out = np.zeros((n, n), dtype=np.float32)
        for s in range(0, n, block):
            out[s:s + block] = (sigs[s:s + block, None, :] == sigs[None, :, :]).mean(axis=2)
        return out


def lsh_candidate_pairs(sigs: np.ndarray, bands: int) -> set[tuple[int, int]]:
    """Locality-sensitive hashing with the banding technique.

    The signature is cut into ``bands`` bands of r rows; two documents become
    candidates if they agree on every row of at least one band. A pair with
    Jaccard s is found with probability 1 − (1 − s^r)^b.
    """
    n, k = sigs.shape
    rows = k // bands
    pairs: set[tuple[int, int]] = set()
    for band in range(bands):
        buckets: dict[bytes, list[int]] = defaultdict(list)
        chunk = sigs[:, band * rows:(band + 1) * rows]
        for doc, key in enumerate(chunk):
            buckets[key.tobytes()].append(doc)
        for members in buckets.values():
            if 1 < len(members) <= 200:  # skip pathological giant buckets
                for x in range(len(members)):
                    for y in range(x + 1, len(members)):
                        pairs.add((members[x], members[y]))
    return pairs
