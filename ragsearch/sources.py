import time
import tomllib
from email.utils import parsedate_to_datetime
from urllib.parse import quote, urlsplit
from xml.etree import ElementTree

import httpx
from bs4 import BeautifulSoup


def clean_html(text):
    return BeautifulSoup(text or "", "html.parser").get_text(" ", strip=True)


def rss_documents(content):
    root = ElementTree.fromstring(content)
    for item in root.findall(".//item"):
        title, url = item.findtext("title"), item.findtext("link")
        node = item.find("{http://purl.org/rss/1.0/modules/content/}encoded")
        body = node.text if node is not None else item.findtext("description", "")
        date = item.findtext("pubDate")
        try:
            date = parsedate_to_datetime(date).date().isoformat() if date else None
        except (ValueError, TypeError):
            date = None
        if title and url and body:
            yield dict(source="rss", title=title, url=url, text=clean_html(body), published_at=date)


class Fetcher:
    def __init__(self):
        self.client = httpx.Client(
            headers={
                "User-Agent": (
                    "rag-search/0.1 (https://github.com/igorshunov/rag-search; study project)"
                )
            },
            timeout=20,
            follow_redirects=True,
        )
        self.last = {}

    def get(self, url, **kwargs):
        host = urlsplit(url).netloc
        for attempt in range(5):
            time.sleep(max(0, 1 - (time.monotonic() - self.last.get(host, 0))))
            self.last[host] = time.monotonic()
            try:
                response = self.client.get(url, **kwargs)
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as exc:
                if attempt == 4 or (
                    exc.response.status_code != 429 and exc.response.status_code < 500
                ):
                    raise
                delay = exc.response.headers.get("Retry-After", "")
                try:
                    seconds = float(delay)
                except ValueError:
                    try:
                        from datetime import UTC, datetime

                        seconds = (parsedate_to_datetime(delay) - datetime.now(UTC)).total_seconds()
                    except (ValueError, TypeError):
                        seconds = 0
                time.sleep(max(seconds, 2**attempt))
            except httpx.RequestError:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError("request retry loop exhausted")


def category_members(fetch, api, category):
    continuation = {}
    while True:
        params = dict(
            action="query",
            list="categorymembers",
            cmtitle=category,
            cmlimit="max",
            format="json",
            maxlag=5,
            **continuation,
        )
        result = fetch.get(api, params=params).json()
        if "error" in result:
            raise ValueError(str(result["error"]))
        yield from result["query"]["categorymembers"]
        if "continue" not in result:
            break
        continuation = result["continue"]


def wiki_page(fetch, api, member):
    params = dict(
        action="query",
        prop="extracts|info|revisions",
        inprop="url",
        rvprop="timestamp",
        explaintext=1,
        pageids=member["pageid"],
        format="json",
        maxlag=5,
    )
    result = fetch.get(api, params=params).json()
    if "error" in result:
        raise ValueError(str(result["error"]))
    page = next(iter(result["query"]["pages"].values()))
    if page.get("extract") and page.get("fullurl"):
        revisions = page.get("revisions", [])
        return dict(
            source="wikipedia",
            title=page["title"],
            url=page["fullurl"],
            text=page["extract"],
            published_at=revisions[0]["timestamp"][:10] if revisions else None,
        )
    return None


def crawl_wiki(fetch, config, existing=()):
    api = config["api"]
    categories = [(name, 0) for name in config["categories"]]
    seen_categories, seen_pages = set(), set()
    while categories and len(seen_pages) < config["limit"]:
        category, depth = categories.pop(0)
        if category in seen_categories:
            continue
        seen_categories.add(category)
        try:
            members = list(category_members(fetch, api, category))
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            print(f"Category error {category}: {exc}", flush=True)
            continue
        for member in members:
            if member["ns"] == 14 and depth < 1:
                categories.append((member["title"], depth + 1))
            if member["ns"] != 0 or member["pageid"] in seen_pages:
                continue
            seen_pages.add(member["pageid"])
            url = "https://ru.wikipedia.org/wiki/" + quote(member["title"].replace(" ", "_"))
            if url in existing:
                print(f"Wikipedia skipped: {member['title']}", flush=True)
                continue
            try:
                page = wiki_page(fetch, api, member)
                if page:
                    yield page
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                print(f"Page error {member['title']}: {exc}", flush=True)
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
                    print("Wikipedia rate limit persists; stopping this source", flush=True)
                    return
            if len(seen_pages) >= config["limit"]:
                return


def crawl(existing=()):
    with open("sources.toml", "rb") as file:
        config = tomllib.load(file)
    fetch = Fetcher()
    try:
        for feed in config["rss"]["feeds"]:
            try:
                yield from rss_documents(fetch.get(feed).content)
            except (httpx.HTTPError, ElementTree.ParseError) as exc:
                print(f"RSS error {feed}: {exc}", flush=True)
        yield from crawl_wiki(fetch, config["wikipedia"], existing)
    finally:
        fetch.client.close()
