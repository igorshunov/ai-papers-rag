import json
from pathlib import Path

from ragsearch.config import SearchOptions
from ragsearch.retrieval import retrieve
from ragsearch.vector import modes


def rank_question(item, mode):
    result = retrieve(SearchOptions(q=item["question"], k=5, mode=mode), full=True)
    if result["mode_used"] != mode:
        raise RuntimeError(f"Requested {mode}, used {result['mode_used']}")
    return next(
        (i for i, row in enumerate(result["results"], 1) if row["url"] in item["urls"]), None
    )


def metrics(ranks):
    return [
        sum(rank is not None and rank <= k for rank in ranks) / len(ranks) for k in (1, 3, 5)
    ] + [sum(1 / rank for rank in ranks if rank) / len(ranks)]


def evaluate():
    questions = [
        json.loads(line) for line in Path("eval/questions.jsonl").read_text().splitlines() if line
    ]
    if not questions:
        raise ValueError("No evaluation questions")
    report = "# Оценка поиска\n\n"
    report += f"Вопросов: {len(questions)}. Релевантность задана ссылками.\n\n"
    report += "| Режим | Группа | Recall@1 | Recall@3 | Recall@5 | MRR |\n"
    report += "|---|---|---:|---:|---:|---:|\n"
    groups = ["en_to_en", "ru_to_ru", "ru_to_en", "all"]
    for mode in modes():
        ranks = []
        for number, item in enumerate(questions, 1):
            ranks.append(rank_question(item, mode))
            print(f"{mode}: {number}/{len(questions)}", flush=True)
        for group in groups:
            selected = [
                rank
                for item, rank in zip(questions, ranks, strict=True)
                if group == "all" or item["group"] == group
            ]
            if selected:
                report += (
                    f"| {mode} | {group} | "
                    + " | ".join(f"{v:.3f}" for v in metrics(selected))
                    + " |\n"
                )
    report += (
        "\nMRR рассчитан по полному ранжированию BM25 и векторного поиска; гибрид "
        "использует RRF с третьим языковым списком и балансировкой результатов. Выборка мала; "
        "вопросы составлены по прочитанным документам корпуса.\n"
    )
    Path("eval/report.md").write_text(report)
    print(report)
