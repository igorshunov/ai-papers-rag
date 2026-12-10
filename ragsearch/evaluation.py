import json
from pathlib import Path

from ragsearch.search import search
from ragsearch.storage import connect


def evaluate():
    questions = [
        json.loads(line) for line in Path("eval/questions.jsonl").read_text().splitlines() if line
    ]
    totals = {1: 0, 3: 0, 5: 0}
    reciprocal = 0.0
    with connect() as db:
        for item in questions:
            results = search(db, item["question"], 5)
            rank = next((i for i, row in enumerate(results, 1) if row["url"] in item["urls"]), None)
            if rank:
                reciprocal += 1 / rank
                for k in totals:
                    totals[k] += rank <= k
    n = len(questions)
    if not n:
        raise ValueError("No evaluation questions")
    report = "# Оценка поиска\n\n" + f"Вопросов: {n}. Релевантность задана ссылками.\n\n"
    report += "| Режим | Recall@1 | Recall@3 | Recall@5 | MRR@5 |\n|---|---:|---:|---:|---:|\n"
    report += (
        f"| BM25 | {totals[1] / n:.3f} | {totals[3] / n:.3f} | "
        f"{totals[5] / n:.3f} | {reciprocal / n:.3f} |\n"
    )
    report += "\nВекторный и гибридный поиск недоступны.\n"
    Path("eval/report.md").write_text(report)
    print(report)
