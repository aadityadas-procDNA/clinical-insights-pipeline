"""serve/hub.py, the one place model files are downloaded, and the Docker model stage that
copies only the files it needs. No network: the download is replaced by a fake."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from clinical_insights.serve import hub

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def downloads(monkeypatch, tmp_path):
    import huggingface_hub
    calls = []

    def fake_download(repo, *, revision, allow_patterns=None):
        calls.append((repo, revision, allow_patterns))
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    return calls


def test_pytorch_takes_the_whole_repo_at_the_pytorch_commit(downloads, tmp_path):
    assert hub.snapshot("teacher", "pytorch") == tmp_path
    assert downloads == [(*hub.MODELS["teacher"], None)]


def test_onnx_takes_only_the_onnx_folder_at_the_onnx_commit(downloads, tmp_path):
    assert hub.snapshot("student", "onnx") == tmp_path / "onnx"
    repo = hub.MODELS["student"][0]
    assert downloads == [(repo, hub.ONNX_REVISIONS["student"], ["onnx/*"])]


def test_onnx_without_published_files_says_what_to_do(downloads, monkeypatch):
    monkeypatch.setitem(hub.ONNX_REVISIONS, "student", None)
    with pytest.raises(RuntimeError, match="CONTEXT_STUDENT_PATH"):
        hub.snapshot("student", "onnx")
    assert downloads == []


def test_unknown_engine(downloads):
    with pytest.raises(ValueError, match="engine"):
        hub.snapshot("teacher", "tensorrt")


def test_main_downloads_what_the_environment_asks_for(downloads, monkeypatch, capsys):
    monkeypatch.setenv("CONTEXT_MODELS", "teacher,student")
    monkeypatch.setenv("CONTEXT_ENGINE", "pytorch")
    hub.main()
    assert [c[0] for c in downloads] == [hub.MODELS["teacher"][0], hub.MODELS["student"][0]]
    assert capsys.readouterr().out.count("downloaded") == 2


def model_stage_copies() -> list[tuple[list[str], str]]:
    """(sources, destination) of each COPY in the Dockerfile's model stage."""
    text = (ROOT / "Dockerfile").read_text("utf-8").replace("\\\n", " ")
    stage = re.search(r"^FROM build AS models$(.*?)^FROM ", text, re.M | re.S).group(1)
    copies = []
    for line in stage.splitlines():
        if line.startswith("COPY "):
            *sources, dest = line.split()[1:]
            assert not any(s.startswith("--") for s in sources), line
            copies.append((sources, dest))
    return copies


def test_model_stage_copies_only_what_the_download_needs(tmp_path):
    """Rebuild the model stage's files in an empty folder, then import hub.py from there with
    site-packages turned off (-S): only those files and the standard library are visible, so
    an import the stage doesn't copy fails here instead of in the Docker build. huggingface_hub
    comes from the image's venv; hub.py imports it only inside snapshot()."""
    copies = model_stage_copies()
    sources = [s for srcs, _ in copies for s in srcs]
    assert "src/clinical_insights/serve/hub.py" in sources
    assert not any(s.rstrip("/") in ("src", "src/clinical_insights") for s in sources), sources
    for srcs, dest in copies:
        assert dest.startswith("/app/") and dest.endswith("/")
        for src in srcs:
            target = tmp_path / dest.removeprefix("/") / Path(src).name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / src, target)
    code = (f"import sys; sys.path.insert(0, {str(tmp_path / 'app' / 'src')!r}); "
            "import clinical_insights.serve.hub as h; print(h.__file__)")
    out = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().startswith(str(tmp_path))
