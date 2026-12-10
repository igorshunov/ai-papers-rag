from collections import defaultdict


def reciprocal_rank_fusion(lists, limit, constant=60):
    scores = defaultdict(float)
    rows = {}
    for results in lists:
        for rank, row in enumerate(results, 1):
            key = row.get("url", row["id"])
            scores[key] += 1 / (constant + rank)
            rows.setdefault(key, row)
    return [
        dict(rows[key], score=score)
        for key, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
    ]
