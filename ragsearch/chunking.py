import re


def chunks(text, size=400, overlap=80):
    if not 300 <= size <= 800 or not 50 <= overlap <= 100:
        raise ValueError("Invalid chunk size or overlap")
    spans = list(re.finditer(r"\S+", text))
    words = [match.group() for match in spans]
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
        yield text[spans[start].start() : spans[end - 1].end()]
        if end == len(words):
            break
        start = max(start + 1, end - overlap)
