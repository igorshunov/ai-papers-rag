import time
import tomllib
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree

import httpx
from bs4 import BeautifulSoup


def clean_html(text):
    return BeautifulSoup(text or "", "html.parser").get_text(" ", strip=True)


def rss_documents(content):
    root = ElementTree.fromstring(content)
    for item in root.findall(".//item"):
        title, url = item.findtext("title"), item.findtext("link")
        content_node = item.find("{http://purl.org/rss/1.0/modules/content/}encoded")
        body = content_node.text if content_node is not None else item.findtext("description", "")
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
            headers={"User-Agent": "rag-search-study/1.0 (educational retrieval)"},
            timeout=20,
            follow_redirects=True,
        )
        self.last = 0.0

    def get(self, url, **kwargs):
        for attempt in range(3):
            time.sleep(max(0, 0.5 - (time.monotonic() - self.last)))
            self.last = time.monotonic()
            try:
                response = self.client.get(url, **kwargs)
                response.raise_for_status()
                return response
            except httpx.HTTPError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)


def crawl_wiki(fetch, config):
    api = config["api"]
    categories = [(name, 0) for name in config["categories"]]
    seen_categories, pageids = set(), set()
    while categories and len(pageids) < config["limit"]:
        category, depth = categories.pop(0)
        if category in seen_categories:
            continue
        seen_categories.add(category)
        continuation = {}
        while True:
            params = dict(
                action="query",
                list="categorymembers",
                cmtitle=category,
                cmlimit="max",
                format="json",
                **continuation,
            )
            result = fetch.get(api, params=params).json()
            for member in result.get("query", {}).get("categorymembers", []):
                if member["ns"] == 0:
                    pageids.add(member["pageid"])
                elif member["ns"] == 14 and depth < 1:
                    categories.append((member["title"], depth + 1))
                if len(pageids) >= config["limit"]:
                    break
            if len(pageids) >= config["limit"] or "continue" not in result:
                break
            continuation = result["continue"]
    ids = list(pageids)
    for start in range(0, len(ids), 20):
        params = dict(
            action="query",
            prop="extracts|info|revisions",
            inprop="url",
            rvprop="timestamp",
            explaintext=1,
            pageids="|".join(map(str, ids[start : start + 20])),
            format="json",
        )
        pages = fetch.get(api, params=params).json()["query"]["pages"]
        for page in pages.values():
            if page.get("extract") and page.get("fullurl"):
                revs = page.get("revisions", [])
                yield dict(
                    source="wikipedia",
                    title=page["title"],
                    url=page["fullurl"],
                    text=page["extract"],
                    published_at=revs[0]["timestamp"][:10] if revs else None,
                )


def crawl():
    with open("sources.toml", "rb") as file:
        config = tomllib.load(file)
    fetch = Fetcher()
    try:
        for feed in config["rss"]["feeds"]:
            try:
                yield from rss_documents(fetch.get(feed).content)
            except (httpx.HTTPError, ElementTree.ParseError) as exc:
                print(f"RSS error {feed}: {exc}", flush=True)
        yield from crawl_wiki(fetch, config["wikipedia"])
    finally:
        fetch.client.close()
