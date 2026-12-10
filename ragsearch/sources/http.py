import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import httpx


def retry_after(response):
    value = response.headers.get("Retry-After", "")
    try:
        return float(value)
    except ValueError:
        try:
            return (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError):
            return 0


def retry_delay(exc, attempt):
    if attempt == 4:
        raise exc
    if isinstance(exc, httpx.HTTPStatusError):
        if exc.response.status_code != 429 and exc.response.status_code < 500:
            raise exc
        return max(retry_after(exc.response), 2**attempt)
    return 2**attempt


class Fetcher:
    def __init__(self):
        self.client = httpx.Client(
            headers={
                "User-Agent": (
                    "ai-papers-rag/0.1 (https://github.com/igorshunov/ai-papers-rag; study project)"
                )
            },
            timeout=20,
            follow_redirects=True,
        )
        self.last = {}

    def wait_for_host(self, host):
        interval = 3 if host == "export.arxiv.org" else 1
        time.sleep(max(0, interval - (time.monotonic() - self.last.get(host, 0))))
        self.last[host] = time.monotonic()

    def get(self, url, **kwargs):
        host = urlsplit(url).netloc
        for attempt in range(5):
            self.wait_for_host(host)
            try:
                response = self.client.get(url, **kwargs)
                response.raise_for_status()
                return response
            except (httpx.HTTPStatusError, httpx.RequestError) as exc:
                time.sleep(retry_delay(exc, attempt))
        raise RuntimeError("request retry loop exhausted")
