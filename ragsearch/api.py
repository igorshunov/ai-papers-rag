from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from ragsearch.bm25 import idf_weights
from ragsearch.config import SearchOptions
from ragsearch.llm import answer_with_fallback
from ragsearch.retrieval import retrieve
from ragsearch.storage import connect
from ragsearch.vector import modes

app = FastAPI(title="ai-papers-rag")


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
        available = modes()
        return {
            "documents": db.execute("SELECT count(*) FROM documents").fetchone()[0],
            "chunks": db.execute("SELECT count(*) FROM chunks").fetchone()[0],
            "vocabulary": db.execute("SELECT count(DISTINCT term) FROM postings").fetchone()[0],
            "sources": dict(
                db.execute("SELECT source,count(*) FROM documents GROUP BY source").fetchall()
            ),
            "source_names": dict(
                db.execute(
                    "SELECT source,max(source_name) FROM documents GROUP BY source"
                ).fetchall()
            ),
            "source_kinds": dict(
                db.execute(
                    "SELECT source_kind,count(*) FROM documents GROUP BY source_kind"
                ).fetchall()
            ),
            "arxiv_date_range": dict(
                zip(
                    ("from", "to"),
                    db.execute(
                        "SELECT min(published_at),max(published_at) FROM documents "
                        "WHERE source_kind='arxiv'"
                    ).fetchone(),
                    strict=True,
                )
            ),
            "modes": available,
            "vector": "доступен" if "vector" in available else "недоступен",
        }


def validate(options):
    if not options.q.strip():
        raise HTTPException(422, "Введите непустой запрос.")
    if options.date_from and options.date_to and options.date_from > options.date_to:
        raise HTTPException(422, "Начальная дата позже конечной.")


@app.get("/search")
def search_endpoint(options: Annotated[SearchOptions, Query()]):
    validate(options)
    return retrieve(options)


@app.get("/ask")
def ask(options: Annotated[SearchOptions, Query()]):
    validate(options)
    options.k = 5
    retrieved = retrieve(options)
    fragments = retrieved["results"]
    with connect() as db:
        weights = idf_weights(db, options.q)
    return {
        "answer": answer_with_fallback(options.q, fragments, weights),
        "fragments": fragments,
        "mode_used": retrieved["mode_used"],
        "sources": [
            {
                "title": f["title"],
                "url": f["url"],
                "source": f["source"],
                "source_name": f["source_name"],
                "date": f["published_at"],
            }
            for f in fragments
        ],
    }


@app.get("/", response_class=HTMLResponse)
def home():
    return Path("ragsearch/static/index.html").read_text(encoding="utf-8")


@app.get("/style.css")
def style():
    return FileResponse("ragsearch/static/style.css", media_type="text/css")
