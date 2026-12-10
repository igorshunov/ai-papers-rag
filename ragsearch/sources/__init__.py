import tomllib
from xml.etree import ElementTree

import httpx

from ragsearch.sources.arxiv import crawl_arxiv
from ragsearch.sources.http import Fetcher
from ragsearch.sources.rss import clean_html as clean_html
from ragsearch.sources.rss import feed_documents, parse_feed

rss_documents = parse_feed


def crawl(existing=None):
    with open("sources.toml", "rb") as file:
        config = tomllib.load(file)
    fetch = Fetcher()
    try:
        try:
            yield from crawl_arxiv(fetch, config["arxiv"])
        except (httpx.HTTPError, ElementTree.ParseError, ValueError) as exc:
            print(f"arXiv error: {exc}", flush=True)
        for feed in config["feeds"]:
            try:
                yield from feed_documents(fetch, feed, existing)
            except (httpx.HTTPError, ElementTree.ParseError, ValueError) as exc:
                print(f"Feed error {feed['url']}: {exc}", flush=True)
    finally:
        fetch.client.close()
