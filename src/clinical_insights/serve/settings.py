"""Service settings, read from environment variables once at startup.

    CONTEXT_MODELS         comma-separated names to load (default "teacher"). Each model
                           takes memory: the teacher peaked near 1.7 GB in experiment E.
    CONTEXT_<NAME>_PATH    load that model from a local folder instead of the Hub,
                           e.g. CONTEXT_STUDENT_PATH=outputs/hub/context-pubmedbert-6l
    CONTEXT_THREADS        CPU threads for inference (default: the library's choice)

Requests without a "model" use the teacher when it is loaded, else the first listed model:
the final test could not show the student matches the teacher (H1 inconclusive).
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from clinical_insights.context import (
    HUB_MODEL,
    HUB_REVISION,
    STUDENT_HUB_MODEL,
    STUDENT_HUB_REVISION,
)

# name -> (Hub repo, pinned commit)
MODELS = {
    "teacher": (HUB_MODEL, HUB_REVISION),
    "student": (STUDENT_HUB_MODEL, STUDENT_HUB_REVISION),
}


@dataclass(frozen=True)
class Settings:
    models: tuple[str, ...] = ("teacher",)
    local_paths: dict[str, str] = field(default_factory=dict)
    threads: int | None = None

    def __post_init__(self):
        unknown = [m for m in self.models if m not in MODELS]
        if not self.models or unknown or len(set(self.models)) != len(self.models):
            raise ValueError(f"CONTEXT_MODELS must list distinct names from {sorted(MODELS)}, "
                             f"got {list(self.models)}")

    @property
    def default(self) -> str:
        return "teacher" if "teacher" in self.models else self.models[0]

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> Settings:
        models = tuple(m.strip() for m in env.get("CONTEXT_MODELS", "teacher").split(",")
                       if m.strip())
        paths = {m: env[f"CONTEXT_{m.upper()}_PATH"] for m in MODELS
                 if env.get(f"CONTEXT_{m.upper()}_PATH")}
        threads = int(env["CONTEXT_THREADS"]) if env.get("CONTEXT_THREADS") else None
        return cls(models=models, local_paths=paths, threads=threads)
