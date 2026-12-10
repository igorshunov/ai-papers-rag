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


def test_fusion_combines_different_chunks_of_one_document():
    first = {"id": 1, "url": "same"}
    second = {"id": 2, "url": "same"}
    other = {"id": 3, "url": "other"}
    rows = reciprocal_rank_fusion([[first, other], [second]], 5)
    assert len(rows) == 2
    assert rows[0]["url"] == "same"
    assert rows[0]["score"] == pytest.approx(2 / 61)


def test_language_balance_includes_other_language():
    from ragsearch.language import balance_results, query_language

    def row(number, lang, score):
        return {"id": number, "url": str(number), "lang": lang, "score": score}

    native = [row(i, "ru", 0.03 - i * 0.001) for i in range(1, 6)]
    foreign = [dict(row(i, "en", 0.02), content_score=0.65) for i in range(6, 9)]
    fused = native + foreign
    results = balance_results(fused, native, [{"score": 0.70}], foreign, "ru")
    assert query_language("обнаружение галлюцинаций моделей") == "ru"
    assert sum(row["lang"] == "en" for row in results[:5]) == 2
    assert len({row["url"] for row in results[:5]}) == 5


def test_consensus_promotion_requires_semantic_support():
    from ragsearch.language import consensus_first

    native = {"id": 1, "url": "ru", "lang": "ru", "score": 0.01}
    foreign = {"id": 2, "url": "en", "lang": "en", "score": 0.03}
    strong = [{"url": "else", "score": 0.8}, {"url": "ru", "score": 0.76}]
    weak = [{"url": "else", "score": 0.8}, {"url": "ru", "score": 0.6}]
    assert consensus_first([foreign, native], [native], strong, "ru")[0]["url"] == "ru"
    assert consensus_first([foreign, native], [native], weak, "ru")[0]["url"] == "en"


def test_cross_candidates_respect_explicit_language_and_source(monkeypatch):
    from ragsearch.config import SearchOptions
    from ragsearch.retrieval import cross_candidates

    calls = []
    monkeypatch.setattr(
        "ragsearch.retrieval.search_cross_language",
        lambda db, query, filters: calls.append(filters) or [],
    )
    options = SearchOptions(q="поиск моделей", lang="ru", source_kind="habr")
    assert cross_candidates(None, options, options.filters())[1] == []
    assert calls == []
    options = SearchOptions(q="поиск моделей", lang="en", source_kind="arxiv")
    cross_candidates(None, options, options.filters())
    assert calls == [{"lang": "en", "source_kind": "arxiv"}]


def test_title_embeddings_are_persisted(tmp_path, monkeypatch):
    from ragsearch.vector import title_vectors

    monkeypatch.setattr("ragsearch.storage.DB", tmp_path / "titles.sqlite3")
    with connect() as db:
        model = FakeEmbedder()
        first = title_vectors(db, model, ["apple", "banana"])
        second = title_vectors(db, model, ["apple", "banana"])
        assert db.execute("SELECT count(*) FROM title_embeddings").fetchone()[0] == 2
        assert np.allclose(first["apple"], second["apple"])
