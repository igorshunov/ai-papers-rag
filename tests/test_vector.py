import pytest
from fastapi.testclient import TestClient

from ragsearch.api import app
from ragsearch.fusion import reciprocal_rank_fusion
from ragsearch.search import index
from ragsearch.storage import connect, save
from ragsearch.vector import search_vector

np = pytest.importorskip("numpy")
pytest.importorskip("hnswlib")


class FakeEmbedder:
    def embed(self, texts):
        for text in texts:
            yield np.array([1.0, 0.1] if "apple" in text else [0.1, 1.0], dtype=np.float32)


def test_fusion():
    a, b = {"id": 1}, {"id": 2}
    result = reciprocal_rank_fusion([[a, b], [b]], 2)
    assert result[0]["id"] == 2
    assert result[0]["score"] == pytest.approx(1 / 62 + 1 / 61)


def test_vector_and_persisted_embeddings(tmp_path, monkeypatch):
    monkeypatch.setattr("ragsearch.storage.DB", tmp_path / "test.sqlite3")
    monkeypatch.setattr("ragsearch.vector.embedder", lambda: FakeEmbedder())
    with connect() as db:
        for number, text in enumerate(["apple", "banana"]):
            save(db, {"url": str(number), "title": text, "text": text, "source": text})
        index(db)
        result = search_vector(db, "apple", 2, {})
        assert result[0]["title"] == "apple"
        assert db.execute("SELECT length(vector) FROM embeddings").fetchone()[0] == 8
        assert search_vector(db, "apple", 2, {"source": "banana"})[0]["title"] == "banana"


def test_unavailable_vector_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr("ragsearch.storage.DB", tmp_path / "test.sqlite3")
    result = TestClient(app).get("/search", params={"q": "apple", "mode": "vector"}).json()
    assert result == {"mode_used": "bm25", "results": []}


def test_hybrid_combines_rankings(tmp_path, monkeypatch):
    monkeypatch.setattr("ragsearch.storage.DB", tmp_path / "test.sqlite3")
    monkeypatch.setattr("ragsearch.retrieval.modes", lambda: ["bm25", "vector", "hybrid"])
    monkeypatch.setattr("ragsearch.vector.embedder", lambda: FakeEmbedder())
    with connect() as db:
        for number, text in enumerate(["apple banana", "banana"]):
            save(db, {"url": str(number), "title": text, "text": text, "source": "rss"})
        index(db)
    result = TestClient(app).get("/search", params={"q": "apple", "mode": "hybrid"}).json()
    assert result["mode_used"] == "hybrid"
    assert len(result["results"]) == 2
