import hashlib
import threading
from functools import lru_cache
from pathlib import Path

INDEX_LOCK = threading.Lock()

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=1)
def embedder():
    try:
        from fastembed import TextEmbedding

        return TextEmbedding(model_name=MODEL)
    except Exception:
        return None


def modes():
    try:
        import hnswlib  # noqa: F401
        import numpy  # noqa: F401

        return ["bm25", "vector", "hybrid"] if embedder() is not None else ["bm25"]
    except ImportError:
        return ["bm25"]


def prepare(db, model):
    import numpy as np

    db.execute("""CREATE TABLE IF NOT EXISTS embeddings(
        chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
        model TEXT NOT NULL, vector BLOB NOT NULL)""")
    missing = db.execute(
        """SELECT c.id,c.text FROM chunks c LEFT JOIN embeddings e
        ON e.chunk_id=c.id AND e.model=? WHERE e.chunk_id IS NULL""",
        (MODEL,),
    ).fetchall()
    for start in range(0, len(missing), 32):
        batch = missing[start : start + 32]
        vectors = model.embed([row["text"] for row in batch])
        db.executemany(
            "INSERT OR REPLACE INTO embeddings VALUES(?,?,?)",
            [
                (row["id"], MODEL, np.asarray(vector, dtype=np.float32).tobytes())
                for row, vector in zip(batch, vectors, strict=True)
            ],
        )
        db.commit()
        print(f"Vector index: {min(start + len(batch), len(missing))}/{len(missing)}", flush=True)


def build_hnsw(matrix, cache_dir):
    import hnswlib

    digest = hashlib.sha256(matrix.tobytes()).hexdigest()
    path = cache_dir / f"hnsw-{digest}.bin"
    idx = hnswlib.Index(space="cosine", dim=matrix.shape[1])
    with INDEX_LOCK:
        if path.exists():
            idx.load_index(str(path), max_elements=len(matrix))
        else:
            idx.init_index(max_elements=len(matrix), ef_construction=100, M=16)
            idx.add_items(matrix)
            idx.save_index(str(path))
    return idx


def nearest(rows, vectors, query, k, cache_dir):
    import numpy as np

    if not rows:
        return []
    matrix = np.stack([np.frombuffer(blob, dtype=np.float32) for blob in vectors])
    idx = build_hnsw(matrix, cache_dir)
    idx.set_ef(max(50, min(k, len(rows))))
    labels, distances = idx.knn_query(np.asarray(query, dtype=np.float32), k=min(k, len(rows)))
    return [
        dict(rows[int(label)], score=float(1 - distance))
        for label, distance in zip(labels[0], distances[0], strict=True)
    ]


def search_vector(db, query, k, filters):
    model = embedder()
    if model is None:
        return []
    prepare(db, model)
    clauses, values = [], []
    for column, value, operator in [
        ("source", filters.get("source"), "="),
        ("source_kind", filters.get("source_kind"), "="),
        ("lang", filters.get("lang"), "="),
        ("published_at", filters.get("date_from"), ">="),
        ("published_at", filters.get("date_to"), "<="),
    ]:
        if value:
            clauses.append(f"d.{column}{operator}?")
            values.append(str(value))
    if filters.get("tag"):
        clauses.append("EXISTS (SELECT 1 FROM json_each(d.tags) WHERE value=?)")
        values.append(filters["tag"])
    where = " AND ".join(clauses) or "1=1"
    records = db.execute(
        "SELECT c.*,d.title,d.url,d.source,d.published_at,d.source_kind,d.lang, "
        "d.tags,d.authors,d.source_name,e.vector FROM chunks c "
        "JOIN documents d ON d.id=c.document_id JOIN embeddings e ON e.chunk_id=c.id "
        f"WHERE e.model=? AND {where} ORDER BY c.id",
        [MODEL, *values],
    ).fetchall()
    rows = [{key: row[key] for key in row.keys() if key != "vector"} for row in records]
    query_vector = next(iter(model.embed([query])))
    database_path = Path(db.execute("PRAGMA database_list").fetchone()[2])
    return nearest(rows, [row["vector"] for row in records], query_vector, k, database_path.parent)


def title_vectors(db, model, titles):
    import numpy as np

    db.execute("""CREATE TABLE IF NOT EXISTS title_embeddings(
        title TEXT NOT NULL, model TEXT NOT NULL, vector BLOB NOT NULL,
        PRIMARY KEY(title, model))""")
    stored = {}
    for title in titles:
        row = db.execute(
            "SELECT vector FROM title_embeddings WHERE title=? AND model=?", (title, MODEL)
        ).fetchone()
        if row:
            stored[title] = np.frombuffer(row[0], dtype=np.float32)
    missing = [title for title in titles if title not in stored]
    for title, vector in zip(missing, model.embed(missing), strict=True):
        value = np.asarray(vector, dtype=np.float32)
        stored[title] = value
        db.execute(
            "INSERT OR REPLACE INTO title_embeddings VALUES(?,?,?)", (title, MODEL, value.tobytes())
        )
    db.commit()
    return stored


def search_cross_language(db, query, filters):
    import numpy as np

    rows = search_vector(db, query, 50, filters)
    unique = list({row["url"]: row for row in reversed(rows)}.values())[::-1]
    if not unique:
        return []
    model = embedder()
    vectors = title_vectors(db, model, list(dict.fromkeys(row["title"] for row in unique)))
    query_vector = np.asarray(next(iter(model.embed([query]))), dtype=np.float32)
    for row in unique:
        title = vectors[row["title"]]
        denom = float(np.linalg.norm(query_vector) * np.linalg.norm(title))
        similarity = float(np.dot(query_vector, title) / denom) if denom else 0.0
        row["content_score"] = row["score"]
        row["score"] = 0.75 * row["score"] + 0.25 * similarity
    return sorted(unique, key=lambda row: -row["score"])
