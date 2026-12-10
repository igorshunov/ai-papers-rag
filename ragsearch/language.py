import re


def query_language(query):
    cyrillic = len(re.findall(r"[А-Яа-яЁё]", query))
    latin = len(re.findall(r"[A-Za-z]", query))
    if not (cyrillic or latin):
        return None
    return "ru" if cyrillic > latin else "en"


def unique_documents(rows):
    seen, result = set(), []
    for row in rows:
        key = row.get("url", row["id"])
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result


def consensus_first(rows, lexical, vector, language):
    if language != "ru" or not lexical or not vector:
        return rows
    top = lexical[0]
    match = next((row for row in vector[:10] if row.get("url") == top.get("url")), None)
    if not match or match["score"] < 0.92 * vector[0]["score"]:
        return rows
    for number, row in enumerate(rows[:5]):
        if row.get("url") == top.get("url"):
            boosted = dict(row, score=max(row["score"], rows[0]["score"] + 1e-9))
            return [boosted, *rows[:number], *rows[number + 1 :]]
    return rows


def balance_results(fused, lexical, vector, cross, language):
    if not language or not cross or not vector:
        return fused
    ratio = cross[0]["content_score"] / max(vector[0]["score"], 1e-9)
    cross_count = (2 if ratio >= 0.75 else 0) if language == "ru" else int(ratio >= 0.9)
    cross_count = min(cross_count, len(cross))
    native_count = 5 - cross_count
    native = [row for row in fused if row.get("lang") == language]
    lexical_native = [row for row in lexical if row.get("lang") == language]
    lexical_count = 2 if language == "ru" else min(4, native_count)
    preferred = unique_documents(lexical_native[:lexical_count] + native)[:native_count]
    chosen = unique_documents(preferred + cross[:cross_count] + fused)[:5]
    keys = {row.get("url", row["id"]) for row in chosen}
    first = [row for row in fused if row.get("url", row["id"]) in keys]
    ordered = first + [row for row in fused if row.get("url", row["id"]) not in keys]
    return consensus_first(ordered, lexical_native, vector, language)
