import math

import pytest
from fastapi.testclient import TestClient

from ragsearch.api import app
from ragsearch.search import answer, chunks, index, search, tokens
from ragsearch.sources import clean_html, rss_documents
from ragsearch.storage import connect, save


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr("ragsearch.storage.DB", tmp_path / "test.sqlite3")
    with connect() as db:
        yield db


def doc(url="https://example.org/1", text="Поисковая система ищет документы.", source="rss"):
    return dict(url=url, text=text, title="Поиск", source=source, published_at="2026-01-01")


def test_save_dedup(db):
    assert save(db, doc()) == "new"
    assert save(db, doc()) == "unchanged"
    assert save(db, doc("https://example.org/2")) == "duplicate"
    assert save(db, doc(text="Измененный текст")) == "changed"
    assert db.execute("select count(*) from documents").fetchone()[0] == 1


def test_empty_document(db):
    assert save(db, doc(text="  ")) == "empty"


def test_normalization_dedup(db):
    save(db, doc(text="один  два"))
    assert save(db, doc("https://example.org/2", "один\nдва")) == "duplicate"


def test_rss():
    xml = (
        b"<rss><channel><item><title>A</title><link>https://example.org</link>"
        b"<description>&lt;b&gt;Hello&lt;/b&gt;</description>"
        b"<pubDate>Mon, 01 Jan 2024 00:00:00 GMT</pubDate></item></channel></rss>"
    )
    item = list(rss_documents(xml))[0]
    assert item["text"] == "Hello"
    assert item["published_at"] == "2024-01-01"


def test_clean_html():
    assert clean_html("<p>Some <b>text</b></p>") == "Some text"


def test_chunk_overlap():
    words = [f"w{i}" for i in range(900)]
    parts = list(chunks(" ".join(words)))
    assert len(parts) == 3
    assert parts[0].split()[-80:] == parts[1].split()[:80]


def test_chunk_sentence_boundary():
    words = ["word"] * 900
    words[409] = "word."
    assert len(next(chunks(" ".join(words))).split()) == 410


@pytest.mark.parametrize("size,overlap", [(299, 80), (801, 80), (400, 49), (400, 101)])
def test_chunk_bounds(size, overlap):
    with pytest.raises(ValueError):
        list(chunks("text", size, overlap))


def test_stemming():
    assert tokens("документы документами") == ["документ", "документ"]
    assert tokens("running runs") == ["run", "run"]
    assert tokens("и the") == []


def test_bm25_score_and_filters(db):
    save(db, doc(text="apple apple banana"))
    save(db, doc("https://example.org/2", "banana carrot", "wikipedia"))
    index(db)
    results = search(db, "apple")
    expected = math.log(2) * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / 2.5))
    assert results[0]["score"] == pytest.approx(expected)
    assert search(db, "apple", source="wikipedia") == []
    assert search(db, "apple", date_from="2027-01-01") == []


def test_answer():
    assert (
        "поисковая"
        in answer(
            "поисковая система",
            [
                {
                    "text": (
                        "Эта поисковая система помогает людям находить документы по запросу. "
                        "Система ранжирует полезные документы и показывает ссылки на источники."
                    )
                }
            ],
        ).lower()
    )
    assert "Недостаточно" in answer("поиск", [])


def test_endpoints(db):
    save(db, doc())
    index(db)
    client = TestClient(app)
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/").status_code == 200
    assert client.get("/stats").json()["documents"] == 1
    assert len(client.get("/search", params={"q": "поисковая"}).json()["results"]) == 1
    result = client.get("/ask", params={"q": "поисковая"}).json()
    assert result["sources"][0]["url"] == "https://example.org/1"


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"q": ""},
        {"q": " "},
        {"q": "x" * 501},
        {"q": "x", "k": 0},
        {"q": "x", "k": 51},
        {"q": "x", "date_from": "bad"},
        {"q": "x", "date_from": "2026-02-01", "date_to": "2026-01-01"},
        {"q": "x", "mode": "unknown"},
    ],
)
def test_validation(db, params):
    assert TestClient(app).get("/search", params=params).status_code == 422


def test_incremental_reindex(db):
    save(db, doc(text="яблоко"))
    save(db, doc("https://example.org/2", "банан"))
    index(db)
    other = db.execute("SELECT id FROM chunks WHERE document_id=2").fetchone()[0]
    save(db, doc(text="груша"))
    index(db, [1])
    assert search(db, "яблоко") == []
    assert search(db, "груша")
    assert db.execute("SELECT id FROM chunks WHERE document_id=2").fetchone()[0] == other


def test_refresh_only_indexes_changes(db, monkeypatch, capsys):
    from ragsearch.cli import refresh

    monkeypatch.setattr("ragsearch.cli.crawl", lambda existing=None: iter([doc()]))
    refresh()
    first_id = db.execute("SELECT id FROM chunks").fetchone()[0]
    refresh()
    assert db.execute("SELECT id FROM chunks").fetchone()[0] == first_id
    assert '"rss:unchanged": 1' in capsys.readouterr().out


def test_llm_mock_transport(monkeypatch):
    import httpx

    from ragsearch.llm import generate

    monkeypatch.setenv("LLM_BASE_URL", "https://example.org/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        assert b"[1]" in request.content
        return httpx.Response(200, json={"choices": [{"message": {"content": "Ответ [1]"}}]})

    assert generate("Вопрос", [{"text": "Источник"}], httpx.MockTransport(handler)) == "Ответ [1]"
