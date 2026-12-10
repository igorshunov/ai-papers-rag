from ragsearch.bm25 import search
from ragsearch.fusion import reciprocal_rank_fusion
from ragsearch.language import balance_results, query_language, unique_documents
from ragsearch.storage import connect
from ragsearch.vector import modes, search_cross_language, search_vector


def cross_candidates(db, options, filters):
    language = query_language(options.q)
    if not language:
        return language, []
    opposite = "en" if language == "ru" else "ru"
    if filters.get("lang") and filters["lang"] != opposite:
        return language, []
    return language, search_cross_language(db, options.q, {**filters, "lang": opposite})


def hybrid_results(db, options, lexical, filters, full):
    vector = search_vector(db, options.q, 50, filters)
    language, cross = cross_candidates(db, options, filters)
    lexical, vector, cross = map(unique_documents, (lexical, vector, cross))
    fused = reciprocal_rank_fusion([lexical, vector, cross], 150)
    ordered = balance_results(fused, lexical, vector, cross, language)
    return ordered if full else ordered[: options.k]


def retrieve(options, full=False):
    available = modes() if options.mode != "bm25" else ["bm25"]
    mode_used = options.mode if options.mode in available else "bm25"
    with connect() as db:
        total = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        limit = 50 if mode_used == "hybrid" else (max(total, 1) if full else options.k)
        filters = options.filters()
        lexical = search(db, options.q, limit, **filters)
        if mode_used == "bm25":
            return {"mode_used": mode_used, "results": lexical}
        try:
            rows = (
                search_vector(db, options.q, options.k if not full else limit, filters)
                if mode_used == "vector"
                else hybrid_results(db, options, lexical, filters, full)
            )
            return {"mode_used": mode_used, "results": rows}
        except Exception:
            return {"mode_used": "bm25", "results": lexical[: options.k]}
