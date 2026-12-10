import pytest


@pytest.fixture(autouse=True)
def no_model_download(monkeypatch):
    monkeypatch.setattr("ragsearch.vector.embedder", lambda: None)
    for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
