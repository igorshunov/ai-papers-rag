import argparse
import json
from collections import Counter

from ragsearch.search import index
from ragsearch.sources import crawl
from ragsearch.storage import connect, save


def refresh():
    db = connect()
    counts = Counter()
    changed_ids = []
    try:
        for doc in crawl():
            result = save(db, doc)
            counts[f"{doc['source']}:{result}"] += 1
            if result in ("new", "changed"):
                changed_ids.append(
                    db.execute("SELECT id FROM documents WHERE url=?", (doc["url"],)).fetchone()[0]
                )
    finally:
        if changed_ids:
            index(db, changed_ids)
        print(json.dumps(counts, ensure_ascii=False), flush=True)
        db.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["ingest", "index", "serve", "refresh", "stats", "eval"])
    parser.add_argument("--refresh-every", type=int, default=0)
    args = parser.parse_args()
    if args.command in ("ingest", "refresh"):
        refresh()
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
        import threading

        import uvicorn

        if args.refresh_every:

            def worker():
                import time

                while True:
                    time.sleep(args.refresh_every * 60)
                    try:
                        refresh()
                    except Exception as exc:
                        print(f"Refresh failed: {exc}", flush=True)

            threading.Thread(target=worker, daemon=True).start()
        uvicorn.run("ragsearch.api:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
