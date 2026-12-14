"""Correctness tests: the fast matrix versions must equal the textbook formulas."""

import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity

from newssim import Corpus, MinHasher, cosine, jaccard, ochiai, tokenize, weighted_jaccard
from newssim.preprocessing import shingles
from newssim.similarity import (lsh_candidate_pairs, pairwise_cosine, pairwise_jaccard,
                                pairwise_weighted_jaccard)


@pytest.fixture(scope="module")
def corpus():
    return Corpus()


# --- reference formulas on hand-computed examples ---------------------------

def test_jaccard_hand_example():
    a, b = {"bank", "rates", "rise"}, {"bank", "rates", "fall", "shares"}
    assert jaccard(a, b) == pytest.approx(2 / 5)
    assert jaccard(set(), set()) == 0.0
    assert jaccard(a, a) == 1.0


def test_cosine_hand_example():
    assert cosine([1, 1, 0], [1, 0, 1]) == pytest.approx(0.5)
    assert cosine([0, 0], [1, 2]) == 0.0
    # cosine ignores length: a vector scaled by 3 is still identical in direction
    assert cosine([1, 2, 3], [3, 6, 9]) == pytest.approx(1.0)


def test_weighted_jaccard_reduces_to_jaccard_on_binary_vectors():
    u, v = np.array([1, 1, 1, 0, 0]), np.array([1, 1, 0, 1, 1])
    assert weighted_jaccard(u, v) == pytest.approx(jaccard({0, 1, 2}, {0, 1, 3, 4}))


def test_ochiai_upper_bounds_jaccard():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = set(rng.integers(0, 30, rng.integers(1, 20)))
        b = set(rng.integers(0, 30, rng.integers(1, 20)))
        assert ochiai(a, b) >= jaccard(a, b) - 1e-12


def test_tokenize_and_shingles():
    assert tokenize("The U.S. economy grew 3% in 2004, analysts said.") == ["economy", "grew", "analysts"]
    assert shingles(["a1", "b2", "c3"], 2) == ["a1_b2", "b2_c3"]


# --- vectorised versions on the real corpus ---------------------------------

def test_query_jaccard_matches_reference(corpus):
    q = corpus.make_query("Chelsea beat Arsenal in a tense Premier League match at Stamford Bridge")
    fast = corpus.query_scores(q, "jaccard")
    for doc in [0, 5, 100, 1500, len(corpus) - 1]:
        assert fast[doc] == pytest.approx(jaccard(q.terms, set(corpus.df.at[doc, "tokens"])))


def test_out_of_vocabulary_words_enlarge_the_union(corpus):
    base = corpus.make_query("football match goals")
    with_oov = corpus.make_query("football match goals zzqxword")
    assert with_oov.out_of_vocabulary == ["zzqxword"]
    assert (corpus.query_scores(with_oov, "jaccard") <= corpus.query_scores(base, "jaccard") + 1e-12).all()


def test_query_cosine_matches_sklearn(corpus):
    q = corpus.make_query("Shares in the bank fell after profits dropped")
    ref = cosine_similarity(q.tfidf, corpus.tfidf).ravel()
    np.testing.assert_allclose(corpus.query_scores(q, "cosine"), ref, atol=1e-9)


def test_pairwise_matrices_match_reference(corpus):
    idx = np.arange(0, len(corpus), 97)
    J = pairwise_jaccard(corpus.binary[idx])
    C = pairwise_cosine(corpus.tfidf[idx])
    W = pairwise_weighted_jaccard(corpus.tfidf[idx])
    for i, a in enumerate(idx):
        for j, b in enumerate(idx):
            sa, sb = set(corpus.df.at[a, "tokens"]), set(corpus.df.at[b, "tokens"])
            assert J[i, j] == pytest.approx(jaccard(sa, sb), abs=1e-6)
            assert C[i, j] == pytest.approx(
                cosine(corpus.tfidf[a].toarray(), corpus.tfidf[b].toarray()), abs=1e-5)
            assert W[i, j] == pytest.approx(
                weighted_jaccard(corpus.tfidf[a].toarray(), corpus.tfidf[b].toarray()), abs=1e-5)


def test_every_article_retrieves_itself_first(corpus):
    """Consistency: a document used as a query must be its own best match."""
    for doc in [0, 42, 999, 2000]:
        q = corpus.make_query(tokens=corpus.df.at[doc, "tokens"])
        for measure in ("jaccard", "cosine", "weighted_jaccard", "minhash"):
            top, scores = corpus.search(q, measure, top_k=1)
            assert top[0] == doc and scores[0] == pytest.approx(1.0)


def test_scores_are_bounded(corpus):
    q = corpus.make_query("government election tax policy minister")
    for measure in ("jaccard", "cosine", "cosine_sublinear", "cosine_tf", "ochiai", "weighted_jaccard", "shingle_jaccard"):
        s = corpus.query_scores(q, measure)
        assert s.min() >= -1e-9 and s.max() <= 1 + 1e-9


# --- MinHash / LSH -------------------------------------------------------------

def test_minhash_estimates_jaccard():
    mh = MinHasher(n_perm=256, seed=1)
    a = {f"w{i}" for i in range(0, 120)}
    b = {f"w{i}" for i in range(40, 160)}           # true J = 80 / 160 = 0.5
    est = mh.estimate(mh.signature(a), mh.signature(b))
    assert est == pytest.approx(0.5, abs=0.1)
    assert mh.estimate(mh.signature(a), mh.signature(a)) == 1.0


def test_lsh_finds_near_duplicates():
    mh = MinHasher(n_perm=128, seed=3)
    base = [f"w{i}" for i in range(100)]
    docs = [base, base[:95] + ["x1", "x2"], [f"z{i}" for i in range(100)]]
    pairs = lsh_candidate_pairs(mh.signatures(docs), bands=32)
    assert (0, 1) in pairs and (0, 2) not in pairs
