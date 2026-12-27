"""Request and response shapes. FastAPI validates every request against these before any
endpoint code runs (a failure is a 422 with the reason), and builds /docs from them."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clinical_insights.serve.spans import find_spans

MAX_ITEMS = 64            # bounds the work per request (a few seconds of CPU at most)
MAX_SENTENCE_CHARS = 5000  # bounds tokenisation work; the model crops to 192 tokens anyway

Label = Literal["present", "absent", "uncertain"]


class Item(BaseModel):
    """One entity mention: the sentence, and either the entity's character span (start, end;
    end exclusive) or the entity's text (entity, plus occurrence if it appears more than once).
    After validation start and end are always set."""

    # extra="forbid": a misspelt field ("begin" for "start") is an error, not silently ignored.
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"sentence": "The patient denied chest pain.", "entity": "chest pain"},
        {"sentence": "No fever on admission, but fever on day 3.", "entity": "fever",
         "occurrence": 2},
        {"sentence": "The patient denied chest pain.", "start": 19, "end": 29}]})

    sentence: str = Field(min_length=1, max_length=MAX_SENTENCE_CHARS)
    start: int | None = Field(None, ge=0, description="index of the entity's first character")
    end: int | None = Field(None, gt=0,
                            description="index just after the entity's last character")
    entity: str | None = Field(None, min_length=1, max_length=MAX_SENTENCE_CHARS,
                               description="the entity's text, found in the sentence "
                                           "(case-insensitive, whole words); instead of "
                                           "start and end")
    occurrence: int | None = Field(None, ge=1, description="which match of `entity`, counting "
                                   "from 1; required when it occurs more than once")

    @model_validator(mode="after")
    def resolve_and_check_span(self) -> Item:
        has_span = self.start is not None or self.end is not None
        if self.entity is not None:
            if has_span:
                raise ValueError("give either start and end, or entity, not both")
            self.start, self.end = self._locate()
        elif self.occurrence is not None:
            raise ValueError("occurrence only applies with entity")
        elif self.start is None or self.end is None:
            raise ValueError("give start and end, or entity")
        if not self.start < self.end <= len(self.sentence):
            raise ValueError(f"need 0 <= start < end <= len(sentence) = {len(self.sentence)}, "
                             f"got start={self.start}, end={self.end}")
        if not self.sentence[self.start:self.end].strip():
            raise ValueError("the entity span is only whitespace")
        return self

    def _locate(self) -> tuple[int, int]:
        matches = find_spans(self.sentence, self.entity)
        where = [(m["start"], m["end"]) for m in matches]
        if not matches:
            raise ValueError(f"entity {self.entity!r} not found in the sentence "
                             "(matching is case-insensitive, on whole words)")
        if self.occurrence is None and len(matches) > 1:
            raise ValueError(f"entity {self.entity!r} occurs {len(matches)} times, at "
                             f"(start, end) {where}; add occurrence (1 to {len(matches)}) "
                             "or give start and end")
        k = self.occurrence or 1
        if k > len(matches):
            raise ValueError(f"occurrence {k} requested, but {self.entity!r} occurs "
                             f"{len(matches)} time(s)")
        return where[k - 1]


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
    start: int
    end: int
    entity: str = Field(description="sentence[start:end], so the caller can check which mention "
                                    "was classified")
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
    engine: str = Field(description="pytorch or onnxruntime")
    parameters: int


class ContextResponse(BaseModel):
    model: ModelInfo
    results: list[Result]


class ModelsResponse(BaseModel):
    default: str
    models: list[ModelInfo]


class SpansRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"sentence": "No fever on admission, but fever on day 3.", "entity": "fever"}]})

    sentence: str = Field(min_length=1, max_length=MAX_SENTENCE_CHARS)
    entity: str = Field(min_length=1, max_length=MAX_SENTENCE_CHARS)


class Span(BaseModel):
    start: int
    end: int
    text: str


class SpansResponse(BaseModel):
    matches: list[Span]


class Health(BaseModel):
    status: Literal["ok"]
    models: list[str]
