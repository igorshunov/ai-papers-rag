import re

from ragsearch.tokenize import tokens


def valid_sentence(sentence, title):
    if not sentence or not (sentence[0].isupper() or sentence[0].isdigit()):
        return False
    if title and sentence.rstrip(".!?…").casefold() == title:
        return False
    if re.search(r"[→←⇒⇨|]", sentence):
        return False
    return bool(re.search(r"[.!?…][»”\"']*$", sentence)) and 8 <= len(sentence.split()) <= 60


def complete_sentences(fragment):
    parts = re.split(r"(?<=[.!?…])\s+|\n+", fragment["text"])
    if fragment.get("position", 0) > 0:
        parts = parts[1:]
    title = fragment.get("title", "").strip().rstrip(".!?…").casefold()
    for sentence in parts:
        sentence = " ".join(sentence.split())
        sentence = re.sub(r"\s+([,.;:!?…])", r"\1", sentence)
        if valid_sentence(sentence, title):
            yield sentence


def answer(query, fragments, weights=None):
    words = set(tokens(query))
    weights = weights or dict.fromkeys(words, 1.0)
    candidates = []
    for number, fragment in enumerate(fragments, 1):
        for sentence in complete_sentences(fragment):
            score = sum(weights.get(word, 0) for word in words & set(tokens(sentence)))
            candidates.append((score, number, sentence))
    candidates.sort(key=lambda item: -item[0])
    chosen, used, seen = [], set(), set()
    for _, number, sentence in candidates:
        if (number in used and len(fragments) >= 2) or sentence.casefold() in seen:
            continue
        seen.add(sentence.casefold())
        chosen.append(f"{sentence} [{number}]")
        used.add(number)
        if len(chosen) == 4:
            break
    if len(chosen) < 2:
        return "Недостаточно полных предложений для ответа."
    return " ".join(chosen)
