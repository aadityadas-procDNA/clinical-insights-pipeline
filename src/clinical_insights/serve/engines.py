"""Inference engines behind one small interface, so the app never depends on PyTorch directly.

An engine has `info` (what is loaded: name, repo, revision, engine, parameters) and
`predict(items) -> [{"label", "scores"}]`, items being dicts with sentence, start, end.
- PyTorchEngine wraps context.model.ContextClassifier.
- OnnxEngine wraps serve.onnx_model.OnnxClassifier (the exported graph, run by ONNX Runtime).
Both tokenise with context/inputs.encode, so they see the same token ids.

torch is imported only by the PyTorch engine: importing this module, the app or the tests
does not need it, and the ONNX Runtime engine never loads it (a test checks this).
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

from clinical_insights.context import LABELS
from clinical_insights.serve.settings import MODELS, ONNX_REVISIONS, ONNX_SUBFOLDER, Settings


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
        clf = (ContextClassifier.load(local_path, device="cpu") if local_path
               else ContextClassifier.load(repo, revision=revision, device="cpu"))
        _check_labels(name, clf.labels)
        info = {"name": name, "repo": repo, "revision": None if local_path else revision,
                "engine": "pytorch",
                "parameters": sum(p.numel() for p in clf.model.parameters())}
        return cls(clf, info, batch_size)

    def predict(self, items: list[dict]) -> list[dict]:
        return self.clf.predict(items, batch_size=self.batch_size)


def onnx_from_hub(name: str) -> Path:
    """Download only the onnx/ folder of the model's Hub repo, at the pinned ONNX commit."""
    repo, _ = MODELS[name]
    revision = ONNX_REVISIONS[name]
    if revision is None:
        raise RuntimeError(
            f"no verified ONNX files are published for {name!r} yet. Export them "
            f"(python -m clinical_insights.serve.onnx_export export --model {name} --out DIR) "
            f"and set CONTEXT_{name.upper()}_PATH=DIR, or set CONTEXT_ENGINE=pytorch.")
    from huggingface_hub import snapshot_download

    root = snapshot_download(repo, revision=revision, allow_patterns=[f"{ONNX_SUBFOLDER}/*"])
    return Path(root) / ONNX_SUBFOLDER


class OnnxEngine:
    def __init__(self, clf, info: dict, batch_size: int = 32):
        self.clf, self.info, self.batch_size = clf, info, batch_size

    @classmethod
    def load(cls, name: str, *, local_path: str | None = None, threads: int | None = None,
             batch_size: int = 32) -> OnnxEngine:
        from clinical_insights.serve.onnx_model import OnnxClassifier

        repo, _ = MODELS[name]
        folder = Path(local_path) if local_path else onnx_from_hub(name)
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
