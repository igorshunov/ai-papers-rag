"""Re-extract previously indexed feed articles lacking preserved block boundaries."""

import json
from collections import Counter

from ragsearch.bm25 import index
from ragsearch.sources.http import Fetcher
from ragsearch.sources.rss import article_text
from ragsearch.storage import connect, save
from ragsearch.vector import embedder, prepare


def main():
    db = connect()
    rows = db.execute("""SELECT * FROM documents WHERE source_kind IN ('habr','lab_blog')
                         AND instr(text,char(10))=0""").fetchall()
    fetcher, changed, counts = Fetcher(), set(), Counter()
    try:
        for number, row in enumerate(rows, 1):
            body = article_text(fetcher, row["url"])
            if not body:
                counts["unavailable"] += 1
                print(f"No main text: {row['url']}", flush=True)
                continue
            item = dict(row)
            item["text"] = body
            item["authors"] = json.loads(row["authors"] or "[]")
            item["tags"] = json.loads(row["tags"] or "[]")
            status = save(db, item)
            counts[status] += 1
            if status in ("changed", "new"):
                changed.add(row["id"])
            print(f"Archived pages {number}/{len(rows)}: {status}", flush=True)
    finally:
        fetcher.client.close()
    index(db, changed)
    model = embedder()
    if model is not None:
        prepare(db, model)
    print(json.dumps(counts, ensure_ascii=False), flush=True)
    db.close()


if __name__ == "__main__":
    main()
