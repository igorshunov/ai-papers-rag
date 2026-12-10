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
