import argparse
import json
from collections import Counter

from ragsearch.search import index
from ragsearch.sources import crawl
from ragsearch.storage import connect, save


def refresh(resume=False):
    db = connect()
    counts = Counter()
    changed_ids = []
    per_source = Counter()
    try:
        existing = {
            row["url"]: (row["feed_hash"], row["text"])
            for row in db.execute("SELECT url,feed_hash,text FROM documents")
        }
        stream = crawl(existing)
        for doc in stream:
            result = save(db, doc)
            counts[f"{doc.get('source_kind', doc['source'])}:{result}"] += 1
            per_source[f"{doc['source']}:{result}"] += 1
            if sum(counts.values()) % 20 == 0:
                print(f"Processed {sum(counts.values())} documents", flush=True)
            if result in ("new", "changed"):
                changed_ids.append(
                    db.execute("SELECT id FROM documents WHERE url=?", (doc["url"],)).fetchone()[0]
                )
    finally:
        if changed_ids:
            index(db, changed_ids)
        print(json.dumps({"totals": counts, "sources": per_source}, ensure_ascii=False), flush=True)
        db.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["ingest", "index", "serve", "refresh", "stats", "eval"])
    parser.add_argument("--refresh-every", type=int, default=0)
    args = parser.parse_args()
    if args.command in ("ingest", "refresh"):
        refresh(resume=args.command == "ingest")
    elif args.command == "index":
        with connect() as db:
            index(db)
    elif args.command == "eval":
        from ragsearch.evaluation import evaluate

        evaluate()
    elif args.command == "stats":
        from ragsearch.api import stats

        print(json.dumps(stats(), ensure_ascii=False, indent=2))
    else:
        import uvicorn

        from ragsearch.worker import RefreshWorker

        worker = RefreshWorker(refresh, args.refresh_every) if args.refresh_every else None
        if worker:
            worker.start()
        try:
            uvicorn.run("ragsearch.api:app", host="127.0.0.1", port=8000)
        finally:
            if worker:
                worker.stop()


if __name__ == "__main__":
    main()
