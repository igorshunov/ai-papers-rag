import re
from datetime import UTC, datetime, timedelta
from xml.etree import ElementTree as ET

from ragsearch.sources.rss import ATOM, clean_html, parse_date


def papers(content, api, name="arXiv"):
    root = ET.fromstring(content)
    for entry in root.findall(f"{ATOM}entry"):
        url = entry.findtext(f"{ATOM}id", "").replace("http://", "https://")
        url = re.sub(r"v\d+$", "", url)
        yield dict(
            title=clean_html(entry.findtext(f"{ATOM}title")),
            url=url,
            text=clean_html(entry.findtext(f"{ATOM}summary")),
            published_at=parse_date(entry.findtext(f"{ATOM}published")),
            authors=[n.text for n in entry.findall(f"{ATOM}author/{ATOM}name") if n.text],
            tags=[n.get("term") for n in entry.findall(f"{ATOM}category") if n.get("term")],
            source=api,
            source_name=name,
            source_kind="arxiv",
            lang="en",
        )


def crawl_arxiv(fetch, config):
    cutoff = (datetime.now(UTC) - timedelta(days=config["days"])).date().isoformat()
    for start in range(0, config["limit"], 200):
        params = dict(
            search_query=config["search_query"],
            sortBy="submittedDate",
            sortOrder="descending",
            start=start,
            max_results=200,
        )
        batch = list(
            papers(
                fetch.get(config["api"], params=params).content,
                config["api"],
                config.get("name", "arXiv"),
            )
        )
        print(f"arXiv offset {start}: {len(batch)} papers", flush=True)
        for paper in batch:
            if not paper["published_at"] or paper["published_at"] < cutoff:
                print(f"arXiv reached cutoff {cutoff}", flush=True)
                return
            if paper["url"] and paper["text"]:
                yield paper
        if len(batch) < 200:
            print("arXiv returned the final page", flush=True)
            return
    print(f"arXiv reached cap {config['limit']}", flush=True)
