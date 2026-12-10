import re

from ragsearch.tokenize import tokens


def answer(query, fragments):
    query_words = set(tokens(query))
    sentences = []
    for number, fragment in enumerate(fragments, 1):
        for sentence in re.split(r"(?<=[.!?])\s+", fragment["text"]):
            score = len(query_words & set(tokens(sentence)))
            if score:
                sentences.append((score, number, sentence))
    if not sentences and fragments:
        for number, fragment in enumerate(fragments[:3], 1):
            parts = re.split(r"(?<=[.!?])\s+", fragment["text"])
            sentence = next((part for part in parts if len(part.split()) >= 8), parts[0])
            sentences.append((0, number, sentence))
    sentences.sort(key=lambda item: -item[0])
    return (
        " ".join(f"{sentence} [{number}]" for _, number, sentence in sentences[:3])
        or "Подходящие фрагменты не найдены."
    )
