import httpx

from ragsearch.sources import Fetcher


def test_retry_after(monkeypatch):
    responses = iter([httpx.Response(429, headers={"Retry-After": "3"}), httpx.Response(200)])
    delays = []
    monkeypatch.setattr("ragsearch.sources.http.time.sleep", delays.append)
    fetcher = Fetcher()
    fetcher.client.close()
    fetcher.client = httpx.Client(transport=httpx.MockTransport(lambda request: next(responses)))
    try:
        assert fetcher.get("https://example.org").status_code == 200
    finally:
        fetcher.client.close()
    assert 3 in delays


def test_arxiv_paginated_window_stops_at_cutoff():
    from datetime import UTC, datetime, timedelta

    from ragsearch.sources.arxiv import crawl_arxiv

    today = datetime.now(UTC)
    fresh = today.isoformat()
    old = (today - timedelta(days=15)).isoformat()

    def entries(date, count):
        rows = "".join(
            f"<entry><id>https://arxiv.org/abs/{i}</id><title>Paper</title>"
            f"<summary>Text</summary><published>{date}</published></entry>"
            for i in range(count)
        )
        return f'<feed xmlns="http://www.w3.org/2005/Atom">{rows}</feed>'.encode()

    class FakeFetcher:
        calls = []

        def get(self, url, params):
            self.calls.append(params["start"])
            return httpx.Response(200, content=entries(fresh if params["start"] == 0 else old, 200))

    fetch = FakeFetcher()
    config = {"api": "https://example.org", "search_query": "cat:cs.AI", "days": 14, "limit": 12000}
    assert len(list(crawl_arxiv(fetch, config))) == 200
    assert fetch.calls == [0, 200]
