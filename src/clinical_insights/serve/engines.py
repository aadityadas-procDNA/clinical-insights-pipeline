"""Inference engines behind one small interface, so the app never depends on PyTorch directly.

An engine has `info` (what is loaded: name, repo, revision, engine, parameters) and
`predict(items) -> [{"label", "scores"}]`, items being dicts with sentence, start, end.
- PyTorchEngine wraps context.model.ContextClassifier.
- OnnxEngine wraps serve.onnx_model.OnnxClassifier (the exported graph, run by ONNX Runtime).
Both tokenise with context/inputs.encode, so they see the same token ids, and both download
through serve/hub.py, as the Docker image's model stage does.

torch is imported only by the PyTorch engine: importing this module, the app or the tests
does not need it, and the ONNX Runtime engine never loads it (a test checks this).
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

from clinical_insights.context import LABELS
from clinical_insights.serve.hub import snapshot
from clinical_insights.serve.settings import MODELS, ONNX_REVISIONS, Settings


class Engine(Protocol):
    info: dict

    def predict(self, items: list[dict]) -> list[dict]: ...


def _check_labels(name: str, labels: list[str]) -> None:
    if labels != list(LABELS):
        raise ValueError(f"{name}: labels {labels}, expected {list(LABELS)}")


class PyTorchEngine:
    def __init__(self, clf, info: dict, batch_size: int = 32):
        self.clf, self.info, self.batch_size = clf, info, batch_size

    @classmethod
    def load(cls, name: str, *, local_path: str | None = None,
             batch_size: int = 32) -> PyTorchEngine:
        from clinical_insights.context.model import ContextClassifier

        repo, revision = MODELS[name]
        # A local folder (offline work) or the Hub at the pinned commit, never "main".
        clf = ContextClassifier.load(local_path or snapshot(name, "pytorch"), device="cpu")
        _check_labels(name, clf.labels)
        info = {"name": name, "repo": repo, "revision": None if local_path else revision,
                "engine": "pytorch",
                "parameters": sum(p.numel() for p in clf.model.parameters())}
        return cls(clf, info, batch_size)

    def predict(self, items: list[dict]) -> list[dict]:
        return self.clf.predict(items, batch_size=self.batch_size)


class OnnxEngine:
    def __init__(self, clf, info: dict, batch_size: int = 32):
        self.clf, self.info, self.batch_size = clf, info, batch_size

    @classmethod
    def load(cls, name: str, *, local_path: str | None = None, threads: int | None = None,
             batch_size: int = 32) -> OnnxEngine:
        from clinical_insights.serve.onnx_model import OnnxClassifier

        repo, _ = MODELS[name]
        folder = Path(local_path) if local_path else snapshot(name, "onnx")
        if not (folder / "model.onnx").is_file():
            raise FileNotFoundError(f"{name}: no model.onnx in {folder} (CONTEXT_ENGINE=onnx "
                                    "needs an exported ONNX folder)")
        clf = OnnxClassifier.load(folder, threads=threads)
        _check_labels(name, clf.labels)
        parameters = clf.export_info.get("parameters")
        if parameters is None:
            raise ValueError(f"{name}: onnx.json in {folder} has no parameter count; "
                             "re-export with serve/onnx_export.py")
        info = {"name": name, "repo": repo,
                "revision": None if local_path else ONNX_REVISIONS[name],
                "engine": "onnxruntime", "parameters": parameters}
        return cls(clf, info, batch_size)

    def predict(self, items: list[dict]) -> list[dict]:
        return self.clf.predict(items, batch_size=self.batch_size)


def load_engines(settings: Settings) -> dict[str, Engine]:
    """Load each configured model once (called at startup, not per request)."""
    paths, bs = settings.local_paths, settings.batch_size
    if settings.engine == "onnx":
        # threads go to each ONNX Runtime session (intra-op threads)
        return {name: OnnxEngine.load(name, local_path=paths.get(name),
                                      threads=settings.threads, batch_size=bs)
                for name in settings.models}
    if settings.threads:
        import torch
        torch.set_num_threads(settings.threads)  # process-wide, as in experiment E
    return {name: PyTorchEngine.load(name, local_path=paths.get(name), batch_size=bs)
            for name in settings.models}
