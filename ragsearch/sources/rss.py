import hashlib
import re
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree as ET

import httpx
from bs4 import BeautifulSoup

ATOM = "{http://www.w3.org/2005/Atom}"


def block_text(node):
    for element in node.select("p,li,h1,h2,h3,h4,h5,h6,blockquote,pre,br"):
        element.insert_before("\n")
        element.insert_after("\n")
    text = node.get_text("", strip=False)
    return "\n".join(line for raw in text.splitlines() if (line := " ".join(raw.split())))


def clean_html(text):
    return block_text(BeautifulSoup(text or "", "html.parser"))


def parse_date(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        try:
            return parsedate_to_datetime(value).date().isoformat()
        except (ValueError, TypeError, OverflowError):
            return None


def atom_items(root):
    for item in root.findall(f"{ATOM}entry"):
        link = next(
            (
                node.get("href")
                for node in item.findall(f"{ATOM}link")
                if node.get("rel", "alternate") == "alternate"
            ),
            None,
        )
        content = item.find(f"{ATOM}content")
        summary = item.find(f"{ATOM}summary")
        body = content if content is not None else summary
        yield dict(
            title=item.findtext(f"{ATOM}title", ""),
            url=link,
            text=clean_html("".join(body.itertext()) if body is not None else ""),
            published_at=parse_date(
                item.findtext(f"{ATOM}published") or item.findtext(f"{ATOM}updated")
            ),
            authors=[node.text for node in item.findall(f"{ATOM}author/{ATOM}name") if node.text],
            tags=[node.get("term") for node in item.findall(f"{ATOM}category") if node.get("term")],
        )


def rss_items(root):
    for item in root.findall(".//item"):
        content = item.find("{http://purl.org/rss/1.0/modules/content/}encoded")
        body = content.text if content is not None else item.findtext("description", "")
        yield dict(
            title=item.findtext("title", ""),
            url=item.findtext("link"),
            text=clean_html(body),
            published_at=parse_date(item.findtext("pubDate")),
            authors=[item.findtext("author")] if item.findtext("author") else [],
            tags=[node.text for node in item.findall("category") if node.text],
        )


def parse_feed(content):
    root = ET.fromstring(content)
    yield from atom_items(root) if root.tag == f"{ATOM}feed" else rss_items(root)


def article_text(fetch, url):
    try:
        soup = BeautifulSoup(fetch.get(url).text, "html.parser")
        for node in soup.select("script,style,nav,footer,header,aside"):
            node.decompose()
        main = soup.select_one("#post-content-body, .tm-article-body, .article-formatted-body")
        main = main or soup.find("article") or soup.find("main")
        return block_text(main) if main else ""
    except httpx.HTTPError as exc:
        print(f"Article error {url}: {exc}", flush=True)
        return ""


def enrich_article(fetch, item, existing):
    item["url"] = re.sub(r"\?.*$", "", item["url"])
    signature = "|".join(["blocks-v2", item["text"], item["published_at"] or "", *item["tags"]])
    item["feed_hash"] = hashlib.sha256(signature.encode()).hexdigest()
    cached = existing.get(item["url"])
    if cached and cached[0] == item["feed_hash"]:
        item["text"] = cached[1]
    elif len(item["text"].split()) < 150:
        full = article_text(fetch, item["url"])
        if len(full.split()) > len(item["text"].split()):
            item["text"] = full
    existing[item["url"]] = (item["feed_hash"], item["text"])
    return item


def feed_documents(fetch, config, existing=None):
    existing = existing if existing is not None else {}
    response = fetch.get(config["url"])
    entries = list(parse_feed(response.content))
    if config["source_kind"] == "lab_blog":
        cutoff = (datetime.now(UTC) - timedelta(days=366)).date().isoformat()
        entries = sorted(
            (item for item in entries if item["published_at"] and item["published_at"] >= cutoff),
            key=lambda item: item["published_at"],
            reverse=True,
        )[:60]
    for item in entries:
        if not item["url"]:
            continue
        item = enrich_article(fetch, item, existing)
        if item["text"]:
            item.update(
                source=config["url"],
                source_name=config.get("name", config["url"]),
                source_kind=config["source_kind"],
                lang=config["lang"],
            )
            yield item
