"""Capture ranking signals for the fixed, existing evaluation questions."""

import json
from pathlib import Path

from ragsearch.bm25 import search
from ragsearch.storage import connect
from ragsearch.vector import search_vector


def main():
    questions = [json.loads(line) for line in Path("eval/questions.jsonl").read_text().splitlines()]
    result = []
    with connect() as db:
        for number, item in enumerate(questions, 1):
            opposite = "ru" if item["group"] == "en_to_en" else "en"
            rankings = [
                search(db, item["question"], 50),
                search_vector(db, item["question"], 50, {}),
                search_vector(db, item["question"], 50, {"lang": opposite}),
            ]
            item["lists"] = [
                [{key: row[key] for key in ("id", "url", "score", "lang")} for row in rows]
                for rows in rankings
            ]
            result.append(item)
            print(f"Signals: {number}/{len(questions)}", flush=True)
    Path("data/ranking-signals.json").write_text(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
