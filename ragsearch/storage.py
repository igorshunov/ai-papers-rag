import hashlib
import sqlite3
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
    CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
    """)
    return db


def save(db, doc):
    text = " ".join(doc["text"].split())
    if not text:
        return "empty"
    digest = hashlib.sha256(text.encode()).hexdigest()
    old = db.execute("SELECT id, text_hash FROM documents WHERE url=?", (doc["url"],)).fetchone()
    duplicate = db.execute(
        "SELECT id FROM documents WHERE text_hash=? AND url<>?", (digest, doc["url"])
    ).fetchone()
    if duplicate:
        return "duplicate"
    if old and old["text_hash"] == digest:
        return "unchanged"
    values = (
        doc["source"],
        doc["title"],
        doc["url"],
        text,
        doc.get("published_at"),
        digest,
        datetime.now(UTC).isoformat(),
    )
    db.execute(
        """INSERT INTO documents(source,title,url,text,published_at,text_hash,fetched_at)
        VALUES(?,?,?,?,?,?,?) ON CONFLICT(url) DO UPDATE SET source=excluded.source,
        title=excluded.title,text=excluded.text,published_at=excluded.published_at,
        text_hash=excluded.text_hash,fetched_at=excluded.fetched_at""",
        values,
    )
    db.commit()
    return "changed" if old else "new"
