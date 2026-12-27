"""The FastAPI app.

    uv run uvicorn clinical_insights.serve.app:app        # then open http://127.0.0.1:8000/docs

Design notes (details in docs/serving_plan.md):
- Models load once, in the lifespan (startup), not per request.
- Endpoints are plain `def`: inference is CPU-bound, so FastAPI runs each call in a worker
  thread and the event loop stays free. An `async def` endpoint calling the model would
  block the loop, and every other request, /health included, would wait.
- One lock around inference: either engine (PyTorch or ONNX Runtime, CONTEXT_ENGINE) already
  spreads one batch over all inference threads, so two batches at once would compete for
  the same cores and both get slower.
- create_app(load=...) takes the loader as an argument, so tests run the real app,
  lifespan included, with fake engines and no model download.
"""
from __future__ import annotations

import re
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request

from clinical_insights.context.cues import STANDARD_NEGATION
from clinical_insights.serve.engines import Engine
from clinical_insights.serve.schemas import (
    ContextRequest,
    ContextResponse,
    Health,
    Item,
    ModelInfo,
    ModelsResponse,
    Result,
    SpansRequest,
    SpansResponse,
)
from clinical_insights.serve.settings import Settings
from clinical_insights.serve.spans import find_spans

_WORD = re.compile(r"\w+")


@dataclass
class Registry:
    """What the endpoints need: the loaded engines, the default name, the inference lock."""

    engines: dict[str, Engine]
    default: str
    lock: threading.Lock = field(default_factory=threading.Lock)


def load_registry(settings: Settings) -> Registry:
    from clinical_insights.serve.engines import load_engines
    return Registry(load_engines(settings), settings.default)


def get_registry(request: Request) -> Registry:
    registry = getattr(request.app.state, "registry", None)
    if registry is None:
        raise HTTPException(503, "models are not loaded")
    return registry


RegistryDep = Annotated[Registry, Depends(get_registry)]


def item_warnings(item: Item) -> list[str]:
    first = _WORD.search(item.sentence[item.start:item.end])
    if first and first.group().lower() in STANDARD_NEGATION:
        return ["span_starts_with_negation"]
    return []


def create_app(load: Callable[[Settings], Registry] = load_registry) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.registry = load(Settings.from_env())
        yield
        app.state.registry = None

    app = FastAPI(
        title="Clinical context detection",
        version="0.1.0",
        description="Is each clinical entity mention present, absent (negated) or uncertain? "
                    "The caller gives the sentence and the entity's character span. Research "
                    "artefact, not for clinical decisions.",
        lifespan=lifespan,
    )

    @app.post("/context", response_model=ContextResponse)
    def context(request: ContextRequest, registry: RegistryDep) -> ContextResponse:
        name = request.model or registry.default
        engine = registry.engines.get(name)
        if engine is None:
            raise HTTPException(400, f"model {name!r} is not loaded; loaded: "
                                     f"{sorted(registry.engines)}")
        items = [{"sentence": it.sentence, "start": it.start, "end": it.end}
                 for it in request.items]
        with registry.lock:
            predictions = engine.predict(items)
        return ContextResponse(
            model=ModelInfo(**engine.info),
            results=[Result(start=it.start, end=it.end, entity=it.sentence[it.start:it.end],
                            label=p["label"], scores=p["scores"], warnings=item_warnings(it))
                     for p, it in zip(predictions, request.items, strict=True)])

    @app.post("/spans", response_model=SpansResponse)
    def spans(request: SpansRequest) -> SpansResponse:
        """Every place `entity` occurs in `sentence` (case-insensitive, whole words), with the
        start and end to send to /context. Needs no model."""
        return SpansResponse(matches=find_spans(request.sentence, request.entity))

    @app.get("/models", response_model=ModelsResponse)
    def models(registry: RegistryDep) -> ModelsResponse:
        return ModelsResponse(default=registry.default,
                              models=[ModelInfo(**e.info) for e in registry.engines.values()])

    @app.get("/health", response_model=Health)
    def health(registry: RegistryDep) -> Health:
        return Health(status="ok", models=sorted(registry.engines))

    return app


app = create_app()
