from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class SearchOptions(BaseModel):
    q: str = Field(min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=50)
    mode: Literal["bm25", "vector", "hybrid"] = "bm25"
    source_kind: str | None = None
    source: str | None = None
    tag: str | None = None
    lang: str | None = None
    date_from: date | None = None
    date_to: date | None = None

    def filters(self):
        return {
            key: str(value)
            for key, value in self.model_dump().items()
            if key in {"source_kind", "source", "tag", "lang", "date_from", "date_to"} and value
        }
