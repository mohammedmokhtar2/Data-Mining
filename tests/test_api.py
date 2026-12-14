"""API smoke tests (FastAPI TestClient, no server needed)."""

from fastapi.testclient import TestClient

from server.app import app

client = TestClient(app)


def test_overview():
    r = client.get("/api/overview").json()
    assert r["n_docs"] == 2126 and r["duplicates_removed"] == 99
    assert set(r["categories"]) == {"business", "entertainment", "politics", "sport", "tech"}


def test_search_returns_both_measures():
    r = client.post("/api/search", json={"text": "Chelsea won the league after beating Arsenal", "top_k": 5})
    assert r.status_code == 200
    body = r.json()
    for m in ("cosine", "jaccard"):
        res = body["results"][m]["results"]
        assert len(res) == 5
        assert all(a["score"] >= b["score"] for a, b in zip(res, res[1:]))
    assert body["results"]["cosine"]["predicted_category"] == "sport"
    assert 0 <= body["agreement"]["overlap"] <= 5


def test_search_rejects_stopword_only_text():
    assert client.post("/api/search", json={"text": "the and of"}).status_code == 422


def test_compare_article_with_itself_scores_one():
    r = client.post("/api/compare", json={"a": {"doc_id": 7}, "b": {"doc_id": 7}}).json()
    for name, value in r["scores"].items():
        assert abs(value - 1.0) < 1e-6, name


def test_compare_requires_exactly_one_reference():
    assert client.post("/api/compare", json={"a": {}, "b": {"doc_id": 1}}).status_code == 422


def test_article_neighbours_exclude_itself():
    r = client.get("/api/article/10").json()
    for m in ("cosine", "jaccard"):
        assert all(n["doc_id"] != 10 for n in r["neighbours"][m])
