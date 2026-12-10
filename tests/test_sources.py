import httpx

from ragsearch.sources import Fetcher, crawl_wiki


def test_wiki_pagination_and_resume():
    class FakeFetcher:
        calls = []

        def get(self, url, params):
            self.calls.append(params)
            if params.get("list"):
                if "cmcontinue" not in params:
                    return httpx.Response(
                        200,
                        json={
                            "query": {
                                "categorymembers": [{"ns": 0, "title": "Existing", "pageid": 1}]
                            },
                            "continue": {"cmcontinue": "next"},
                        },
                    )
                return httpx.Response(
                    200,
                    json={"query": {"categorymembers": [{"ns": 0, "title": "Fresh", "pageid": 2}]}},
                )
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": {
                            "2": {
                                "title": "Fresh",
                                "fullurl": "https://ru.wikipedia.org/wiki/Fresh",
                                "extract": "document",
                                "revisions": [{"timestamp": "2026-01-02T00:00:00Z"}],
                            }
                        }
                    }
                },
            )

    fetch = FakeFetcher()
    docs = list(
        crawl_wiki(
            fetch,
            {"api": "https://example.org", "categories": ["cat"], "limit": 20},
            {"https://ru.wikipedia.org/wiki/Existing"},
        )
    )
    assert len(docs) == 1 and docs[0]["title"] == "Fresh"
    assert sum("pageids" in call for call in fetch.calls) == 1
    assert all(call["maxlag"] == 5 for call in fetch.calls)


def test_retry_after(monkeypatch):
    responses = iter([httpx.Response(429, headers={"Retry-After": "3"}), httpx.Response(200)])
    delays = []
    monkeypatch.setattr("ragsearch.sources.time.sleep", delays.append)
    fetcher = Fetcher()
    fetcher.client.close()
    fetcher.client = httpx.Client(transport=httpx.MockTransport(lambda request: next(responses)))
    try:
        assert fetcher.get("https://example.org").status_code == 200
    finally:
        fetcher.client.close()
    assert 3 in delays
