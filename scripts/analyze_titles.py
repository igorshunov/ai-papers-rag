"""Compare semantic title signals for the fixed multilingual evaluation set."""

import json
from pathlib import Path

import numpy as np

from ragsearch.storage import connect
from ragsearch.vector import embedder


def main():
    questions = json.loads(Path("data/ranking-signals.json").read_text())
    model = embedder()
    ids = {row["id"] for item in questions for row in item["lists"][2]}
    with connect() as db:
        titles = {
            row["id"]: row["title"]
            for row in db.execute(
                "SELECT c.id,d.title FROM chunks c JOIN documents d ON d.id=c.document_id"
            )
            if row["id"] in ids
        }
    unique = list(dict.fromkeys(titles.values()))
    title_vectors = dict(zip(unique, model.embed(unique), strict=True))
    for number, item in enumerate(questions, 1):
        query = next(iter(model.embed([item["question"]])))
        for row in item["lists"][2]:
            v = title_vectors[titles[row["id"]]]
            row["title_score"] = float(
                np.dot(query, v) / (np.linalg.norm(query) * np.linalg.norm(v))
            )
        print(f"Titles: {number}/{len(questions)}", flush=True)
    Path("data/ranking-titles.json").write_text(json.dumps(questions, ensure_ascii=False))


if __name__ == "__main__":
    main()
