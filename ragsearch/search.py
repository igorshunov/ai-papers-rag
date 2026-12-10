import math
import re
from collections import Counter, defaultdict

import snowballstemmer

RU = snowballstemmer.stemmer("russian")
EN = snowballstemmer.stemmer("english")
STOP = set(
    "и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее "
    "мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть "
    "был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть "
    "надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда "
    "кто этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы the a an "
    "and or to of in is are for on with as by".split()
)


def tokens(text):
    words = re.findall(r"[a-zа-яё0-9]+", text.lower())
    return [
        RU.stemWord(w) if re.search("[а-яё]", w) else EN.stemWord(w) for w in words if w not in STOP
    ]


def chunks(text, size=400, overlap=80):
    if not 300 <= size <= 800 or not 50 <= overlap <= 100:
        raise ValueError("Invalid chunk size or overlap")
    words = text.split()
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        if end < len(words):
            lo, hi = max(start + 1, end - int(size * 0.15)), min(len(words), end + int(size * 0.15))
            boundaries = [
                i for i in range(lo, hi + 1) if re.search(r'[.!?][»”"\)]*$', words[i - 1])
            ]
            if boundaries:
                end = min(boundaries, key=lambda x: abs(x - end))
        yield " ".join(words[start:end])
        if end == len(words):
            break
        start = max(start + 1, end - overlap)


def index(db, ids=None):
    if ids is None:
        db.execute("DELETE FROM postings")
        db.execute("DELETE FROM chunks")
        docs = db.execute("SELECT id,text FROM documents").fetchall()
    else:
        docs = []
        for document_id in ids:
            db.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
            docs.append(
                db.execute("SELECT id,text FROM documents WHERE id=?", (document_id,)).fetchone()
            )
    for doc in docs:
        for position, text in enumerate(chunks(doc["text"])):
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


def search(db, query, k=5, source=None, date_from=None, date_to=None):
    words = set(tokens(query))
    if not words:
        return []
    filters, args = [], []
    for condition, value in [
        ("d.source=?", source),
        ("d.published_at>=?", date_from),
        ("d.published_at<=?", date_to),
    ]:
        if value:
            filters.append(condition)
            args.append(value)
    where = " AND ".join(filters) or "1=1"
    rows = db.execute(
        "SELECT c.*,d.title,d.url,d.source,d.published_at FROM chunks c "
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


def answer(query, fragments):
    query_words = set(tokens(query))
    sentences = []
    for number, fragment in enumerate(fragments, 1):
        for sentence in re.split(r"(?<=[.!?])\s+", fragment["text"]):
            score = len(query_words & set(tokens(sentence)))
            if score:
                sentences.append((score, number, sentence))
    sentences.sort(key=lambda item: -item[0])
    return (
        " ".join(f"{sentence} [{number}]" for _, number, sentence in sentences[:3])
        or "Подходящие фрагменты не найдены."
    )
