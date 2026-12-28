"""The Docker images' measurement script, and the build files' agreement with pyproject.
Docker itself runs in CI (.github/workflows/docker.yml); these need no Docker."""

import ast
import copy
import io
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from clinical_insights.serve import image_check as ic
from clinical_insights.serve.schemas import ContextRequest

ROOT = Path(__file__).resolve().parents[1]


def test_probes_are_valid_requests():
    request = ContextRequest(items=ic.PROBES)
    assert len(request.items) == len(ic.PROBES) == 12
    second_fever = request.items[7]
    assert second_fever.sentence[second_fever.start:second_fever.end] == "fever"
    assert second_fever.start > second_fever.sentence.index("fever")


def test_script_uses_only_the_standard_library():
    """CI runs it with the runner's Python, where none of the project is installed."""
    tree = ast.parse((ROOT / "src/clinical_insights/serve/image_check.py").read_text("utf-8"))
    modules = {alias.name.split(".")[0] for node in ast.walk(tree)
               if isinstance(node, ast.Import) for alias in node.names}
    modules |= {node.module.split(".")[0] for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.module}
    assert modules - {"__future__"} <= sys.stdlib_module_names


def test_sizes_code_measures_packages_and_models(tmp_path):
    (tmp_path / "blob").write_bytes(b"x" * 1000)
    env = {**os.environ, "HF_HOME": str(tmp_path)}
    out = subprocess.run([sys.executable, "-c", ic.SIZES_CODE], check=True, env=env,
                         capture_output=True, text=True).stdout
    sizes = json.loads(out)
    assert all(isinstance(v, int) for v in sizes["packages"].values())
    assert sizes["packages"]["fastapi"] > 0
    assert sizes["models"] == 1000


def test_load_code_reports_seconds_and_models(monkeypatch):
    """LOAD_CODE's last line is "<seconds> <models>", which measure() parses."""
    from clinical_insights.serve import engines
    monkeypatch.setenv("CONTEXT_MODELS", "teacher,student")
    monkeypatch.setattr(engines, "load_engines", lambda s: dict.fromkeys(s.models))
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    exec(ic.LOAD_CODE, {})
    seconds, models = out.getvalue().splitlines()[-1].split()
    assert float(seconds) >= 0 and models == "student,teacher"


def test_largest_packages_skips_metadata_and_sorts():
    sizes = {"torch": 900_000_000, "torch-2.16.0.dist-info": 5_000_000, "numpy": 40_000_000,
             "six.py": 35_000}
    assert ic.largest_packages(sizes, n=2) == [["torch", 900.0], ["numpy", 40.0]]


def run(engine, labels, scores=None):
    preds = [{"label": lab, "scores": scores or {"present": 0.9, "absent": 0.05,
                                                 "uncertain": 0.05}} for lab in labels]
    return {"engine": engine, "models": ["student"], "image_bytes": 400_000_000,
            "compressed_bytes": 150_000_000, "site_packages_mb": 130.0, "models_mb": 254.0,
            "offline_load_s": 1.5, "start_s": 2.0,
            "memory_after_probes": {"current_mb": 900, "peak_mb": 1100},
            "largest_packages": [["onnxruntime", 60.0]],
            "predictions": {"student": {"engine": engine, "revision": "x",
                                        "predictions": preds}}}


def test_compare_agreement():
    onnx = run("onnx", ["absent", "present"])
    torch = run("pytorch", ["absent", "present"],
                {"present": 0.90001, "absent": 0.05, "uncertain": 0.04999})
    report, ok = ic.compare([onnx, torch])
    assert ok
    assert "| student | 2 | 2 | 1.0e-05 |" in report
    assert "| Image size | 400 MB | 400 MB |" in report
    assert "All labels agree." in report


def test_compare_flags_a_label_difference():
    report, ok = ic.compare([run("onnx", ["absent", "present"]),
                             run("pytorch", ["absent", "uncertain"])])
    assert not ok
    assert "| student | 2 | 1 |" in report
    assert "Labels differ" in report


def test_compare_needs_a_shared_model():
    other = copy.deepcopy(run("pytorch", ["absent"]))
    other["predictions"] = {"teacher": other["predictions"]["student"]}
    _, ok = ic.compare([run("onnx", ["absent"]), other])
    assert not ok


def test_dockerfile_groups_match_pyproject():
    groups = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["dependency-groups"]
    dockerfile = (ROOT / "Dockerfile").read_text("utf-8")
    onnx = re.search(r'onnx\)\s+groups="([^"]+)"', dockerfile).group(1)
    pytorch = re.search(r'pytorch\)\s+groups="([^"]+)"', dockerfile).group(1)

    def names(flags):
        found = re.findall(r"--only-group (\S+)", flags)
        assert found and all(g in groups for g in found), found
        return [re.split(r"[=<>\[ ]", req)[0] for g in found for req in groups[g]]

    onnx_pkgs, pytorch_pkgs = names(onnx), names(pytorch)
    assert {"onnxruntime", "tokenizers", "fastapi", "uvicorn"} <= set(onnx_pkgs)
    assert not {"torch", "transformers"} & set(onnx_pkgs)
    assert {"torch", "transformers", "fastapi", "uvicorn"} <= set(pytorch_pkgs)
    assert "onnxruntime" not in pytorch_pkgs


@pytest.mark.parametrize("path", ["data/raw/x.txt", "outputs/onnx/model.onnx", ".venv/x",
                                  "notebooks/06_try_api_colab.ipynb", "mlflow.db"])
def test_dockerignore_is_a_whitelist(path):
    lines = [ln.strip() for ln in (ROOT / ".dockerignore").read_text("utf-8").splitlines()
             if ln.strip() and not ln.startswith("#")]
    assert lines[0] == "*"
    allowed = [ln[1:].rstrip("/") for ln in lines if ln.startswith("!")]
    assert set(allowed) == {"pyproject.toml", "uv.lock", "src"}
    assert not any(path == a or path.startswith(a + "/") for a in allowed)
