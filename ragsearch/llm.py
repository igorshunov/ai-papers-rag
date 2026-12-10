import os
import re

import httpx


def generate(question, fragments, transport=None):
    base, key, model = (os.getenv(name) for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"))
    if not all((base, key, model)):
        return None
    context = "\n\n".join(f"[{i}] {row['text']}" for i, row in enumerate(fragments, 1))
    messages = [
        {"role": "system", "content": "Отвечай по источникам, указывай номера ссылок [1], [2]."},
        {"role": "user", "content": f"Вопрос: {question}\nИсточники:\n{context}"},
    ]
    with httpx.Client(timeout=30, transport=transport) as client:
        response = client.post(
            f"{base.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "messages": messages},
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


def answer_with_fallback(question, fragments, weights=None):
    from ragsearch.answer import answer

    try:
        generated = generate(question, fragments) if fragments else None
        if generated:
            citations = [int(value) for value in re.findall(r"\[(\d+)\]", generated)]
            if not citations or any(number < 1 or number > len(fragments) for number in citations):
                raise ValueError("Invalid source citations")
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
        return answer(question, fragments, weights) + " (Генерация недоступна, показана выжимка.)"
    return generated or answer(question, fragments, weights)
