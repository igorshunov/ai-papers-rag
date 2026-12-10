"""Re-extract feed articles after a change to HTML block parsing."""

import json
import time
import tomllib
from collections import Counter

from ragsearch.bm25 import index
from ragsearch.sources.http import Fetcher
from ragsearch.sources.rss import feed_documents
from ragsearch.storage import connect, save
from ragsearch.vector import embedder, prepare


def reparse():
    with open("sources.toml", "rb") as file:
        feeds = tomllib.load(file)["feeds"]
    db = connect()
    existing = {
        row["url"]: (row["feed_hash"], row["text"])
        for row in db.execute("SELECT url,feed_hash,text FROM documents")
    }
    counts, changed = Counter(), set()
    fetcher = Fetcher()
    try:
        for feed in feeds:
            try:
                for item in feed_documents(fetcher, feed, existing):
                    result = save(db, item)
                    counts[f"{item['source_kind']}:{result}"] += 1
                    if result in ("new", "changed"):
                        changed.add(
                            db.execute(
                                "SELECT id FROM documents WHERE url=?", (item["url"],)
                            ).fetchone()[0]
                        )
                    if sum(counts.values()) % 20 == 0:
                        print(f"Reparsed {sum(counts.values())} feed items", flush=True)
            except Exception as exc:
                print(f"Feed error {feed['url']}: {exc}", flush=True)
    finally:
        fetcher.client.close()
    start = time.monotonic()
    index(db, changed)
    print(
        f"Reindexed {len(changed)} documents in {time.monotonic() - start:.2f} seconds", flush=True
    )
    model = embedder()
    if model is not None:
        start = time.monotonic()
        prepare(db, model)
        print(f"Embedded changed chunks in {time.monotonic() - start:.2f} seconds", flush=True)
    print(json.dumps(counts, ensure_ascii=False), flush=True)
    db.close()


if __name__ == "__main__":
    reparse()
