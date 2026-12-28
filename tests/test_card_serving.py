"""The model cards' ONNX/API section: numbers come from results/, revisions are the pinned ones."""
import json

import pytest

from clinical_insights.serve.card import SERVING, serving_section
from clinical_insights.serve.settings import MODELS, ONNX_REVISIONS


@pytest.mark.parametrize("name", ["teacher", "student"])
def test_section_reads_results_and_pins(name):
    text = serving_section(name)
    run = json.loads((SERVING / "onnx" / "onnx.json").read_text(encoding="utf-8"))["models"][name]
    image = json.loads((SERVING / "docker" / "image_onnx.json").read_text(encoding="utf-8"))
    assert text.startswith("## ONNX files and an HTTP API\n")
    assert text.endswith("\n\n")
    assert f"{run['speed']['batch1']['onnx_ms_per_entity']:.1f} with ONNX Runtime" in text
    assert f"{run['memory']['onnx']['rss_ready_mb']:.0f} MB with ONNX Runtime" in text
    assert f"{image['image_bytes'] / 1e6:,.0f} MB" in text
    assert f"`{MODELS[name][1][:7]}` for the PyTorch weights" in text
    assert f"`{ONNX_REVISIONS[name][:7]}` for `onnx/`" in text
    assert f'"model": "{name}"' in text
    assert '"content-type: application/json" \\\n  -d ' in text  # shell line continuation kept
    for f in ("model.onnx", "model.onnx.data", "verification.json"):
        assert f"`{f}`" in text


def test_speed_note_and_other_model():
    text = serving_section("student", speed_note="Another CPU.")
    assert "Another CPU.\n" in text
    assert "this model and the teacher" in text


def test_refuses_an_export_from_other_weights(tmp_path):
    for sub in ("onnx", "docker"):
        (tmp_path / sub).mkdir()
    onnx = json.loads((SERVING / "onnx" / "onnx.json").read_text(encoding="utf-8"))
    onnx["models"]["teacher"]["export"]["revision"] = "0" * 40
    (tmp_path / "onnx" / "onnx.json").write_text(json.dumps(onnx), encoding="utf-8")
    (tmp_path / "docker" / "image_onnx.json").write_text(
        (SERVING / "docker" / "image_onnx.json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="exported from"):
        serving_section("teacher", serving=tmp_path)
