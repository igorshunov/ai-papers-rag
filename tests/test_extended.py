import json
from datetime import UTC, datetime, timedelta
from threading import Event

import httpx
import pytest
from fastapi.testclient import TestClient

from ragsearch.api import app
from ragsearch.bm25 import index, search
from ragsearch.config import SearchOptions
from ragsearch.llm import answer_with_fallback
from ragsearch.sources.arxiv import crawl_arxiv, papers
from ragsearch.sources.rss import article_text, parse_date, parse_feed
from ragsearch.storage import connect, save
from ragsearch.worker import RefreshWorker


def test_arxiv_parses_version_authors_and_categories():
    xml = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
    <id>http://arxiv.org/abs/1234.56789v3</id><title> Machine learning </title>
    <summary>Abstract</summary><published>2026-12-10T00:00:00Z</published>
    <author><name>Researcher</name></author><category term="cs.LG"/>
    </entry></feed>"""
    row = list(papers(xml, "https://example.org/api"))[0]
    assert row["url"] == "https://arxiv.org/abs/1234.56789"
    assert row["authors"] == ["Researcher"] and row["tags"] == ["cs.LG"]
    assert row["lang"] == "en" and row["source_kind"] == "arxiv"


def test_arxiv_stops_at_cutoff():
    old = (datetime.now(UTC) - timedelta(days=20)).isoformat()
    payload = f"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
    <id>https://arxiv.org/abs/1234.56789v1</id><title>Old</title>
    <summary>Abstract</summary><published>{old}</published></entry></feed>""".encode()

    class Fetcher:
        def get(self, url, params):
            assert params["max_results"] == 200 and params["start"] == 0
            return httpx.Response(200, content=payload)

    assert (
        list(
            crawl_arxiv(
                Fetcher(), {"api": "a", "days": 14, "limit": 400, "search_query": "cat:cs.AI"}
            )
        )
        == []
    )


def test_atom_feed():
    xml = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
    <title>Paper</title><link href="https://example.org"/><summary>Some text</summary>
    <published>2026-12-01T10:00:00Z</published><category term="ai"/>
    </entry></feed>"""
    item = list(parse_feed(xml))[0]
    assert item["tags"] == ["ai"] and item["published_at"] == "2026-12-01"


@pytest.mark.parametrize(
    "value,expected",
    [
        ("2026-12-01T10:00:00Z", "2026-12-01"),
        ("Mon, 01 Jan 2024 00:00:00 GMT", "2024-01-01"),
        ("invalid", None),
        (None, None),
    ],
)
def test_parse_date(value, expected):
    assert parse_date(value) == expected


def test_article_main_text():
    class Fetcher:
        def get(self, url):
            return httpx.Response(200, text="<header>ignore</header><main><p>Useful</p></main>")

    assert article_text(Fetcher(), "https://example.org") == "Useful"


def test_article_fetch_error():
    class Fetcher:
        def get(self, url):
            raise httpx.ConnectError("offline")

    assert article_text(Fetcher(), "https://example.org") == ""


@pytest.fixture
def indexed(tmp_path, monkeypatch):
    monkeypatch.setattr("ragsearch.storage.DB", tmp_path / "test.sqlite3")
    with connect() as db:
        for number, (kind, lang, tags) in enumerate(
            [("arxiv", "en", ["cs.LG"]), ("habr", "ru", ["AI"])]
        ):
            save(
                db,
                {
                    "url": str(number),
                    "title": "Apple",
                    "text": f"apple item {number}",
                    "source": f"feed{number}",
                    "source_kind": kind,
                    "lang": lang,
                    "tags": tags,
                    "published_at": "2026-12-01",
                },
            )
        index(db)
        yield db


@pytest.mark.parametrize(
    "filter_key,value,expected",
    [
        ("source_kind", "arxiv", "0"),
        ("source_kind", "habr", "1"),
        ("source", "feed0", "0"),
        ("lang", "ru", "1"),
        ("tag", "cs.LG", "0"),
        ("tag", "AI", "1"),
        ("date_from", "2026-11-30", "0"),
        ("date_to", "2026-12-02", "0"),
    ],
)
def test_filters(indexed, filter_key, value, expected):
    rows = search(indexed, "apple", 5, **{filter_key: value})
    assert rows and (expected in [row["url"] for row in rows])
    if filter_key not in ("date_from", "date_to"):
        assert len(rows) == 1


def test_arxiv_one_chunk_with_title(indexed):
    row = indexed.execute("SELECT text FROM chunks WHERE document_id=1").fetchone()
    assert row["text"].startswith("Apple. ")


def test_api_filters(indexed):
    response = TestClient(app).get(
        "/search", params={"q": "apple", "source_kind": "arxiv", "tag": "cs.LG"}
    )
    assert response.status_code == 200
    assert [row["url"] for row in response.json()["results"]] == ["0"]


def test_options_date_range_is_reported_in_russian(indexed):
    response = TestClient(app).get(
        "/ask", params={"q": "apple", "date_from": "2026-02-01", "date_to": "2026-01-01"}
    )
    assert response.status_code == 422 and "дата" in response.json()["detail"]


def test_worker_stops():
    called = Event()
    worker = RefreshWorker(called.set, 0.0001)
    worker.start()
    assert called.wait(1)
    worker.stop()
    assert not worker.thread.is_alive()


def test_llm_http_failure_falls_back(monkeypatch):
    for key, value in [
        ("LLM_BASE_URL", "https://example.org"),
        ("LLM_API_KEY", "fake"),
        ("LLM_MODEL", "fake"),
    ]:
        monkeypatch.setenv(key, value)
    real_client = httpx.Client
    transport = httpx.MockTransport(lambda request: httpx.Response(503, json={"error": "offline"}))
    monkeypatch.setattr(
        "ragsearch.llm.httpx.Client", lambda **kwargs: real_client(transport=transport)
    )
    result = answer_with_fallback("apple", [{"text": "apple text."}])
    assert "apple text" in result and "недоступна" in result


def test_options_export_filters():
    options = SearchOptions(q="AI", lang="en", source_kind="arxiv")
    assert json.loads(json.dumps(options.filters())) == {"lang": "en", "source_kind": "arxiv"}


def test_feed_without_description_fetches_article():
    from ragsearch.sources.rss import feed_documents

    recent = datetime.now(UTC).strftime("%a, %d %b %Y %H:%M:%S GMT")
    feed = (
        f"<rss><channel><item><title>A</title><link>https://example.org/a</link>"
        f"<pubDate>{recent}</pubDate></item></channel></rss>"
    )

    class Fetcher:
        def get(self, url):
            if url.endswith("feed"):
                return httpx.Response(200, text=feed)
            return httpx.Response(200, text="<article>Full article text</article>")

    config = {"url": "https://example.org/feed", "source_kind": "lab_blog", "lang": "en"}
    assert list(feed_documents(Fetcher(), config))[0]["text"] == "Full article text"


def test_llm_invalid_citation_falls_back(monkeypatch):
    monkeypatch.setattr("ragsearch.llm.generate", lambda question, fragments: "No citation")
    result = answer_with_fallback("apple", [{"text": "apple result."}])
    assert "apple result" in result and "недоступна" in result


def test_cross_language_answer_quotes_source_when_no_terms_match():
    from ragsearch.answer import answer

    fragments = [
        {"text": "A short title. A long scientific abstract with useful information about models."}
    ]
    result = answer("русский вопрос", fragments)
    assert "scientific abstract" in result and "[1]" in result
    assert "не найдены" not in result


def test_llm_transport_error_falls_back(monkeypatch):
    for key, value in [
        ("LLM_BASE_URL", "https://example.org"),
        ("LLM_API_KEY", "fake"),
        ("LLM_MODEL", "fake"),
    ]:
        monkeypatch.setenv(key, value)
    real_client = httpx.Client

    def fail(request):
        raise httpx.ConnectError("offline", request=request)

    monkeypatch.setattr(
        "ragsearch.llm.httpx.Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(fail)),
    )
    result = answer_with_fallback("apple", [{"text": "apple result."}])
    assert "apple result" in result and "недоступна" in result


def test_stylesheet_endpoint(indexed):
    response = TestClient(app).get("/style.css")
    assert response.status_code == 200 and "text/css" in response.headers["content-type"]


def test_mrr_rank_can_exceed_five(tmp_path, monkeypatch):
    from ragsearch.evaluation import rank_question

    monkeypatch.setattr("ragsearch.storage.DB", tmp_path / "eval.sqlite3")
    with connect() as db:
        for number in range(6):
            save(db, {"url": str(number), "title": "T", "text": f"apple {number}", "source": "rss"})
        index(db)
    assert rank_question({"question": "apple", "urls": ["5"]}, "bm25") == 6
