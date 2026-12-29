"""Which model files the service takes from the Hugging Face Hub, and the download itself.

Both engines download through snapshot(), and so does the Docker image's model stage
(`python -m clinical_insights.serve.hub`), so the image holds exactly the files the server
reads. This module imports only the pinned commits (serve/settings.py, context/__init__.py)
and huggingface_hub. The model stage copies just those files, so an edit anywhere else in
the code doesn't download the models again (Docker rebuilds a step when a file copied
before it changes).
"""
from __future__ import annotations

from pathlib import Path

from clinical_insights.serve.settings import MODELS, ONNX_REVISIONS, ONNX_SUBFOLDER, Settings


def snapshot(name: str, engine: str) -> Path:
    """The folder holding `name`'s files for `engine`, at the pinned commit, never "main".
    Downloaded once, then read from the Hugging Face cache.

    pytorch: the whole repo at the PyTorch commit (the ONNX files came in a later commit).
    onnx: only the onnx/ folder, at the ONNX commit.
    """
    repo, revision = MODELS[name]
    if engine == "onnx":
        revision = ONNX_REVISIONS[name]
        if revision is None:
            raise RuntimeError(
                f"no verified ONNX files are published for {name!r} yet. Export them "
                f"(python -m clinical_insights.serve.onnx_export export --model {name} --out DIR) "
                f"and set CONTEXT_{name.upper()}_PATH=DIR, or set CONTEXT_ENGINE=pytorch.")
    elif engine != "pytorch":
        raise ValueError(f"unknown engine {engine!r}")
    from huggingface_hub import snapshot_download

    if engine == "pytorch":
        return Path(snapshot_download(repo, revision=revision))
    root = snapshot_download(repo, revision=revision, allow_patterns=[f"{ONNX_SUBFOLDER}/*"])
    return Path(root) / ONNX_SUBFOLDER


def main() -> None:
    """Download what CONTEXT_ENGINE and CONTEXT_MODELS ask for (the Docker model stage)."""
    settings = Settings.from_env()
    for name in settings.models:
        print("downloaded", name, settings.engine, snapshot(name, settings.engine))


if __name__ == "__main__":
    main()
