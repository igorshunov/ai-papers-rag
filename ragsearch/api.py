from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse

from ragsearch.llm import generate
from ragsearch.search import answer, search
from ragsearch.storage import connect

app = FastAPI(title="rag-search")


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422, content={"detail": "Проверьте запрос, даты и параметры поиска."}
    )


@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.get("/stats")
def stats():
    with connect() as db:
        return {
            "documents": db.execute("SELECT count(*) FROM documents").fetchone()[0],
            "chunks": db.execute("SELECT count(*) FROM chunks").fetchone()[0],
            "vocabulary": db.execute("SELECT count(DISTINCT term) FROM postings").fetchone()[0],
            "sources": dict(
                db.execute("SELECT source,count(*) FROM documents GROUP BY source").fetchall()
            ),
            "modes": ["bm25"],
            "vector": "недоступен",
        }


def retrieve(q, k, mode, source, date_from, date_to):
    if not q.strip():
        raise HTTPException(422, "Введите непустой запрос.")
    if date_from and date_to and date_from > date_to:
        raise HTTPException(422, "Начальная дата позже конечной.")
    if mode != "bm25":
        raise HTTPException(503, "Векторный поиск пока недоступен.")
    with connect() as db:
        return search(
            db,
            q,
            k,
            source,
            str(date_from) if date_from else None,
            str(date_to) if date_to else None,
        )


@app.get("/search")
def search_endpoint(
    q: str = Query(min_length=1, max_length=500),
    k: int = Query(default=5, ge=1, le=50),
    mode: Literal["bm25", "vector", "hybrid"] = "bm25",
    source: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
):
    return retrieve(q, k, mode, source, date_from, date_to)


@app.get("/ask")
def ask(
    q: str = Query(min_length=1, max_length=500),
    mode: Literal["bm25", "vector", "hybrid"] = "bm25",
    source: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
):
    fragments = retrieve(q, 5, mode, source, date_from, date_to)
    return {
        "answer": (generate(q, fragments) if fragments else None) or answer(q, fragments),
        "fragments": fragments,
        "sources": [{"title": f["title"], "url": f["url"]} for f in fragments],
    }


@app.get("/", response_class=HTMLResponse)
def home():
    return Path("ragsearch/static/index.html").read_text(encoding="utf-8")
