"""Request and response shapes. FastAPI validates every request against these before any
endpoint code runs (a failure is a 422 with the reason), and builds /docs from them."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_ITEMS = 64            # bounds the work per request (a few seconds of CPU at most)
MAX_SENTENCE_CHARS = 5000  # bounds tokenisation work; the model crops to 192 tokens anyway

Label = Literal["present", "absent", "uncertain"]


class Item(BaseModel):
    """One entity mention: the sentence and the entity's character span (end exclusive)."""

    # extra="forbid": a misspelt field ("begin" for "start") is an error, not silently ignored.
    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "examples": [{"sentence": "The patient denied chest pain.", "start": 18, "end": 28}]})

    sentence: str = Field(min_length=1, max_length=MAX_SENTENCE_CHARS)
    start: int = Field(ge=0, description="index of the entity's first character")
    end: int = Field(gt=0, description="index just after the entity's last character")

    @model_validator(mode="after")
    def span_is_inside_and_not_blank(self) -> Item:
        if not self.start < self.end <= len(self.sentence):
            raise ValueError(f"need 0 <= start < end <= len(sentence) = {len(self.sentence)}, "
                             f"got start={self.start}, end={self.end}")
        if not self.sentence[self.start:self.end].strip():
            raise ValueError("the entity span is only whitespace")
        return self


class ContextRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = Field(None, description="a name from GET /models; default: teacher")
    items: list[Item] = Field(min_length=1, max_length=MAX_ITEMS)


class Scores(BaseModel):
    """Class probabilities from the model's softmax. Uncalibrated: the teacher is mildly
    overconfident (temperature 1.9 fits best on dev)."""

    present: float
    absent: float
    uncertain: float


class Result(BaseModel):
    label: Label
    scores: Scores
    warnings: list[str] = Field(
        description="span_starts_with_negation: the span's first word is a negation word, so an "
                    "upstream step may have put the cue inside the entity, where absent recall "
                    "drops (phase 4)")


class ModelInfo(BaseModel):
    name: str
    repo: str
    revision: str | None = Field(description="Hub commit; null when loaded from a local folder")
    engine: str
    parameters: int


class ContextResponse(BaseModel):
    model: ModelInfo
    results: list[Result]


class ModelsResponse(BaseModel):
    default: str
    models: list[ModelInfo]


class Health(BaseModel):
    status: Literal["ok"]
    models: list[str]
