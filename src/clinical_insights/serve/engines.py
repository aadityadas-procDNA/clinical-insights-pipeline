"""Inference engines behind one small interface, so the app never depends on PyTorch directly.

An engine has `info` (what is loaded: name, repo, revision, engine, parameters) and
`predict(items) -> [{"label", "scores"}]`, items being dicts with sentence, start, end.
PyTorchEngine wraps the existing ContextClassifier; an ONNX Runtime engine (step 3 of the
plan) will implement the same two members, sharing tokenisation (context/inputs.encode).

torch is imported only inside PyTorchEngine.load: importing this module, the app or the
tests does not need it, and the ONNX Runtime image will not install it.
"""
from __future__ import annotations

from typing import Protocol

from clinical_insights.context import LABELS
from clinical_insights.serve.settings import MODELS, Settings


class Engine(Protocol):
    info: dict

    def predict(self, items: list[dict]) -> list[dict]: ...


class PyTorchEngine:
    def __init__(self, clf, info: dict):
        self.clf, self.info = clf, info

    @classmethod
    def load(cls, name: str, *, local_path: str | None = None) -> PyTorchEngine:
        from clinical_insights.context.model import ContextClassifier

        repo, revision = MODELS[name]
        # A local folder (offline work) or the Hub at the pinned commit, never "main".
        clf = (ContextClassifier.load(local_path, device="cpu") if local_path
               else ContextClassifier.load(repo, revision=revision, device="cpu"))
        if clf.labels != list(LABELS):
            raise ValueError(f"{name}: labels {clf.labels}, expected {list(LABELS)}")
        info = {"name": name, "repo": repo, "revision": None if local_path else revision,
                "engine": "pytorch",
                "parameters": sum(p.numel() for p in clf.model.parameters())}
        return cls(clf, info)

    def predict(self, items: list[dict]) -> list[dict]:
        return self.clf.predict(items, batch_size=32)


def load_engines(settings: Settings) -> dict[str, Engine]:
    """Load each configured model once (called at startup, not per request)."""
    if settings.threads:
        import torch
        torch.set_num_threads(settings.threads)  # process-wide, as in experiment E
    return {name: PyTorchEngine.load(name, local_path=settings.local_paths.get(name))
            for name in settings.models}
