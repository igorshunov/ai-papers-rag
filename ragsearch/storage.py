import hashlib
import json
import sqlite3
import tomllib
from datetime import UTC, datetime
from pathlib import Path

DB = Path("data/rag.sqlite3")


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    db.executescript("""
    PRAGMA foreign_keys=ON;
    CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY, source TEXT, title TEXT,
        url TEXT UNIQUE, text TEXT, published_at TEXT, text_hash TEXT, fetched_at TEXT);
    CREATE INDEX IF NOT EXISTS document_hash ON documents(text_hash);
    CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, document_id INTEGER REFERENCES
        documents(id) ON DELETE CASCADE, position INTEGER, text TEXT, n_tokens INTEGER);
    CREATE TABLE IF NOT EXISTS postings(term TEXT, chunk_id INTEGER REFERENCES chunks(id)
        ON DELETE CASCADE, frequency INTEGER, PRIMARY KEY(term, chunk_id));
    CREATE INDEX IF NOT EXISTS postings_term ON postings(term);
    CREATE INDEX IF NOT EXISTS postings_chunk ON postings(chunk_id);
    CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
    """)
    columns = {row[1] for row in db.execute("PRAGMA table_info(documents)")}
    for name in ("source_kind", "lang", "authors", "tags", "feed_hash", "source_name"):
        if name not in columns:
            db.execute(f"ALTER TABLE documents ADD COLUMN {name} TEXT")
    if "source_name" not in columns:
        populate_source_names(db)
    return db


def populate_source_names(db):
    with open("sources.toml", "rb") as file:
        config = tomllib.load(file)
    names = [(feed["name"], feed["url"]) for feed in config["feeds"]]
    names.append((config["arxiv"]["name"], config["arxiv"]["api"]))
    db.executemany("UPDATE documents SET source_name=? WHERE source=?", names)
    db.execute("UPDATE documents SET source_name=source WHERE source_name IS NULL")
    db.commit()


def save(db, doc):
    text = "\n".join(line for raw in doc["text"].splitlines() if (line := " ".join(raw.split())))
    if not text:
        return "empty"
    digest = hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
    old = db.execute(
        "SELECT id, text_hash, text, source FROM documents WHERE url=?", (doc["url"],)
    ).fetchone()
    duplicate = db.execute(
        "SELECT id FROM documents WHERE text_hash=? AND url<>?", (digest, doc["url"])
    ).fetchone()
    if duplicate:
        return "duplicate"
    if old and old["text_hash"] == digest and old["text"] == text:
        if doc["source"] == old["source"]:
            db.execute(
                "UPDATE documents SET feed_hash=COALESCE(?,feed_hash), source_name=? WHERE id=?",
                (doc.get("feed_hash"), doc.get("source_name", doc["source"]), old["id"]),
            )
            db.commit()
        return "unchanged"
    values = (
        doc["source"],
        doc["title"],
        doc["url"],
        text,
        doc.get("published_at"),
        digest,
        datetime.now(UTC).isoformat(),
        doc.get("source_kind", doc["source"]),
        doc.get("lang"),
        json.dumps(doc.get("authors", []), ensure_ascii=False),
        json.dumps(doc.get("tags", []), ensure_ascii=False),
        doc.get("feed_hash"),
        doc.get("source_name", doc["source"]),
    )
    db.execute(
        """INSERT INTO documents(source,title,url,text,published_at,text_hash,fetched_at,
        source_kind,lang,authors,tags,feed_hash,source_name)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(url) DO UPDATE SET source=excluded.source,
        title=excluded.title,text=excluded.text,published_at=excluded.published_at,
        text_hash=excluded.text_hash,fetched_at=excluded.fetched_at,source_kind=excluded.source_kind,
        lang=excluded.lang,authors=excluded.authors,tags=excluded.tags,feed_hash=excluded.feed_hash,
        source_name=excluded.source_name""",
        values,
    )
    db.commit()
    return "changed" if old else "new"
