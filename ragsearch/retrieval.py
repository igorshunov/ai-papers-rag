from ragsearch.bm25 import search
from ragsearch.fusion import reciprocal_rank_fusion
from ragsearch.storage import connect
from ragsearch.vector import modes, search_vector


def retrieve(options, full=False):
    available = modes() if options.mode != "bm25" else ["bm25"]
    mode_used = options.mode if options.mode in available else "bm25"
    with connect() as db:
        total = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        limit = 50 if mode_used == "hybrid" else (max(total, 1) if full else options.k)
        lexical = search(db, options.q, limit, **options.filters())
        if mode_used == "bm25":
            return {"mode_used": mode_used, "results": lexical}
        try:
            vector = search_vector(db, options.q, limit, options.filters())
            rows = (
                vector
                if mode_used == "vector"
                else reciprocal_rank_fusion([lexical, vector], 100 if full else options.k)
            )
            return {"mode_used": mode_used, "results": rows}
        except Exception:
            return {"mode_used": "bm25", "results": lexical[: options.k]}
