import math
from collections import Counter, defaultdict

from ragsearch.chunking import chunks
from ragsearch.tokenize import tokens


def index(db, ids=None):
    if ids is None:
        db.execute("DELETE FROM postings")
        db.execute("DELETE FROM chunks")
        docs = db.execute("SELECT id,text,title,source_kind FROM documents").fetchall()
    else:
        docs = []
        for document_id in ids:
            db.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
            docs.append(
                db.execute(
                    "SELECT id,text,title,source_kind FROM documents WHERE id=?", (document_id,)
                ).fetchone()
            )
    for doc in docs:
        chunk_texts = (
            [doc["title"] + ". " + doc["text"]]
            if doc["source_kind"] == "arxiv"
            else chunks(doc["text"])
        )
        for position, text in enumerate(chunk_texts):
            counts = Counter(tokens(text))
            cur = db.execute(
                "INSERT INTO chunks(document_id,position,text,n_tokens) VALUES(?,?,?,?)",
                (doc["id"], position, text, sum(counts.values())),
            )
            db.executemany(
                "INSERT INTO postings VALUES(?,?,?)",
                [(word, cur.lastrowid, count) for word, count in counts.items()],
            )
    db.commit()


def search(db, query, k=5, **filters):
    words = set(tokens(query))
    if not words:
        return []
    clauses, args = [], []
    for condition, value in [
        ("d.source=?", filters.get("source")),
        ("d.source_kind=?", filters.get("source_kind")),
        ("d.lang=?", filters.get("lang")),
        ("EXISTS (SELECT 1 FROM json_each(d.tags) WHERE value=?)", filters.get("tag")),
        ("d.published_at>=?", filters.get("date_from")),
        ("d.published_at<=?", filters.get("date_to")),
    ]:
        if value:
            clauses.append(condition)
            args.append(value)
    where = " AND ".join(clauses) or "1=1"
    rows = db.execute(
        "SELECT c.*,d.title,d.url,d.source,d.published_at,d.source_kind,d.lang, "
        "d.tags,d.authors,d.source_name FROM chunks c "
        f"JOIN documents d ON d.id=c.document_id WHERE {where}",
        args,
    ).fetchall()
    byid = {row["id"]: row for row in rows}
    if not rows:
        return []
    avg = sum(row["n_tokens"] for row in rows) / len(rows) or 1
    scores = defaultdict(float)
    for word in words:
        hits = [
            (row["chunk_id"], row["frequency"])
            for row in db.execute("SELECT chunk_id,frequency FROM postings WHERE term=?", (word,))
            if row["chunk_id"] in byid
        ]
        if not hits:
            continue
        idf = math.log(1 + (len(rows) - len(hits) + 0.5) / (len(hits) + 0.5))
        for cid, freq in hits:
            length = byid[cid]["n_tokens"]
            scores[cid] += idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * length / avg))
    result = []
    for cid, score in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]:
        row = dict(byid[cid])
        row["score"] = score
        result.append(row)
    return result


def idf_weights(db, query):
    total = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
    result = {}
    for word in set(tokens(query)):
        frequency = db.execute("SELECT count(*) FROM postings WHERE term=?", (word,)).fetchone()[0]
        result[word] = math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
    return result
