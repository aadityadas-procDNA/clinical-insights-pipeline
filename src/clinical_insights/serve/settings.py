"""Service settings, read from environment variables once at startup.

    CONTEXT_MODELS         comma-separated names to load (default "teacher"). Each model
                           takes memory: the teacher peaked near 1.7 GB in experiment E.
    CONTEXT_ENGINE         "onnx" (default) or "pytorch". ONNX Runtime became the default in
                           step 3: same labels on all 1,748 dev examples, faster at batch 1,
                           less memory (docs/serving_plan.md, "Step 3 result").
    CONTEXT_<NAME>_PATH    load that model from a local folder instead of the Hub. The folder
                           must suit the engine: an exported ONNX folder (serve/onnx_export.py
                           export) for "onnx", a PyTorch model folder for "pytorch", e.g.
                           CONTEXT_STUDENT_PATH=outputs/hub/context-pubmedbert-6l
    CONTEXT_THREADS        CPU threads for inference (default: the library's choice)
    CONTEXT_BATCH_SIZE     items per model call inside one request (default 32). The best
                           value depends on the machine: on the Kaggle CPU both engines were
                           fastest per entity at 1, on experiment E's CPU at 32.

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

# name -> (Hub repo, pinned commit of the PyTorch weights)
MODELS = {
    "teacher": (HUB_MODEL, HUB_REVISION),
    "student": (STUDENT_HUB_MODEL, STUDENT_HUB_REVISION),
}
ENGINES = ("onnx", "pytorch")
# The ONNX files live in the same Hub repos, in an onnx/ folder, added by a later commit than
# the PyTorch weights. name -> that commit (None would mean nothing published, and then the
# ONNX engine needs CONTEXT_<NAME>_PATH). Published 2026-12-28: exported from the pinned
# PyTorch commits above, 0 of 1,748 dev labels changed (onnx/verification.json in each repo).
ONNX_SUBFOLDER = "onnx"
ONNX_REVISIONS: dict[str, str | None] = {
    "teacher": "c7c4e3cc152e17b96eedf9b2ab203287a047ce0b",
    "student": "b1303c699e1fe3604a9ff14910450966cf0e04a8",
}


@dataclass(frozen=True)
class Settings:
    models: tuple[str, ...] = ("teacher",)
    local_paths: dict[str, str] = field(default_factory=dict)
    threads: int | None = None
    engine: str = "onnx"
    batch_size: int = 32

    def __post_init__(self):
        unknown = [m for m in self.models if m not in MODELS]
        if not self.models or unknown or len(set(self.models)) != len(self.models):
            raise ValueError(f"CONTEXT_MODELS must list distinct names from {sorted(MODELS)}, "
                             f"got {list(self.models)}")
        if self.engine not in ENGINES:
            raise ValueError(f"CONTEXT_ENGINE must be one of {list(ENGINES)}, "
                             f"got {self.engine!r}")
        if self.batch_size < 1:
            raise ValueError(f"CONTEXT_BATCH_SIZE must be at least 1, got {self.batch_size}")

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
        return cls(models=models, local_paths=paths, threads=threads,
                   engine=env.get("CONTEXT_ENGINE", "onnx").strip().lower(),
                   batch_size=int(env.get("CONTEXT_BATCH_SIZE") or 32))
