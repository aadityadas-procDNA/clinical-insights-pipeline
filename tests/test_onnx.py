"""ONNX export and the ONNX Runtime classifier, on a tiny random model (offline, seconds):
same labels and near-identical probabilities as PyTorch, and no torch on the ONNX side."""
import json
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from transformers import BertConfig, BertModel, BertTokenizerFast  # noqa: E402

from clinical_insights.context.inputs import E_END, E_START  # noqa: E402
from clinical_insights.context.model import (  # noqa: E402
    ContextClassifier,
    MarkerClassifier,
    save_classifier,
)
from clinical_insights.serve import engines  # noqa: E402
from clinical_insights.serve.engines import OnnxEngine, PyTorchEngine  # noqa: E402
from clinical_insights.serve.onnx_export import (  # noqa: E402
    decide,
    export_model,
    prepare,
    verify,
)
from clinical_insights.serve.onnx_model import OnnxClassifier, softmax  # noqa: E402

WORDS = ["the", "patient", "denied", "chest", "pain", ".", "no", "fever", "on", "admission"]


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    vocab = tmp_path_factory.mktemp("tok") / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]) + "\n")
    tok = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    tok.add_special_tokens({"additional_special_tokens": [E_START, E_END]})
    torch.manual_seed(0)
    encoder = BertModel(BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=2,
                                   num_attention_heads=2, intermediate_size=64,
                                   max_position_embeddings=64), add_pooling_layer=False)
    pt_dir = tmp_path_factory.mktemp("pt")
    save_classifier(MarkerClassifier(encoder).eval(), tok, pt_dir, base_model="tiny-test-bert",
                    max_length=32)
    onnx_dir = tmp_path_factory.mktemp("onnx")
    info = export_model(ContextClassifier.load(pt_dir, device="cpu"), onnx_dir,
                        source={"name": "tiny", "repo": None, "revision": None})
    return pt_dir, onnx_dir, info


def items():
    a = "the patient denied chest pain ."
    b = "no fever on admission , the patient denied chest pain on admission ."
    return [{"sentence": a, "start": 19, "end": 29}, {"sentence": b, "start": 3, "end": 8},
            {"sentence": a, "start": 4, "end": 11}, {"sentence": b, "start": 48, "end": 52}]


def test_export_writes_the_folder_and_records_how(folders):
    _, onnx_dir, info = folders
    assert {"model.onnx", "config.json", "onnx.json", "tokenizer.json"} <= set(info["files"])
    assert info["exporter"].startswith("torch.onnx.export") and info["opset"] >= 17
    assert "model.onnx" in info["sha256"] and info["model_mb"] > 0
    assert info["parameters"] > 0
    assert set(info["sha256"]) == {f.name for f in onnx_dir.glob("model.onnx*")}
    assert json.loads((onnx_dir / "onnx.json").read_text())["sha256"] == info["sha256"]


@pytest.mark.parametrize("batch_size", [1, 3, 32])
def test_onnx_matches_pytorch(folders, batch_size):
    """Batch 3 over 4 items: one padded batch of mixed lengths and one of a single item."""
    pt_dir, onnx_dir, _ = folders
    pt = ContextClassifier.load(pt_dir, device="cpu").predict(items(), batch_size=batch_size)
    ox = OnnxClassifier.load(onnx_dir, threads=1).predict(items(), batch_size=batch_size)
    assert [p["label"] for p in pt] == [o["label"] for o in ox]
    for p, o in zip(pt, ox, strict=True):
        for k in p["scores"]:
            assert o["scores"][k] == pytest.approx(p["scores"][k], abs=1e-5)


def test_onnx_rejects_a_bad_span(folders):
    with pytest.raises(ValueError, match="bad entity span"):
        OnnxClassifier.load(folders[1]).predict([{"sentence": "abc", "start": 2, "end": 9}])


def test_verify_counts_changes_and_applies_the_threshold(folders):
    pt_dir, onnx_dir, _ = folders
    dev = [{**it, "id": f"x{k}", "label": "present"} for k, it in enumerate(items())]
    r = verify(ContextClassifier.load(pt_dir, device="cpu"), OnnxClassifier.load(onnx_dir),
               dev)
    assert r["labels_changed"] == 0 and r["passed"] and r["max_abs_prob_diff"] < 1e-5


def test_decide_follows_the_plan_rule():
    def m(passed, onnx_ms):
        return {"teacher": {"verify": {"passed": passed}, "speed": {"batch1": {
            "onnx_ms_per_entity": onnx_ms, "pytorch_ms_per_entity": 100.0}}}}
    assert decide(m(True, 90.0))["onnx_default"] is True
    assert decide(m(True, 110.0))["onnx_default"] is False
    assert decide(m(False, 50.0))["onnx_default"] is False


def test_softmax_is_stable_for_large_logits():
    import numpy as np
    p = softmax(np.array([[1000.0, 0.0, -1000.0]], dtype=np.float32))
    assert np.isfinite(p).all() and p[0, 0] == pytest.approx(1.0)


def test_onnx_side_never_imports_torch(folders):
    """What the ONNX Runtime image runs: load and predict without torch being imported."""
    code = ("import sys, json\n"
            "from clinical_insights.serve.onnx_model import OnnxClassifier\n"
            f"clf = OnnxClassifier.load({str(folders[1])!r})\n"
            f"clf.predict({items()!r})\n"
            "print(json.dumps('torch' in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True).stdout.strip().splitlines()[-1]
    assert out == "false"


def test_tokenizer_matches_transformers(folders):
    from transformers import AutoTokenizer

    from clinical_insights.context.inputs import encode
    from clinical_insights.serve.onnx_model import Tokenizer

    pt_dir, onnx_dir, _ = folders
    hf, rt = AutoTokenizer.from_pretrained(pt_dir), Tokenizer(onnx_dir)
    for it in items():
        assert encode(rt, it["sentence"], it["start"], it["end"], 32) == \
            encode(hf, it["sentence"], it["start"], it["end"], 32)
    assert (rt.cls_token_id, rt.sep_token_id, rt.pad_token_id) == \
        (hf.cls_token_id, hf.sep_token_id, hf.pad_token_id)


def test_onnx_engine_matches_pytorch_engine_and_describes_itself(folders):
    pt_dir, onnx_dir, _ = folders
    pt = PyTorchEngine.load("student", local_path=str(pt_dir), batch_size=3)
    ox = OnnxEngine.load("student", local_path=str(onnx_dir), threads=1, batch_size=3)
    assert [p["label"] for p in pt.predict(items())] == [o["label"] for o in ox.predict(items())]
    assert ox.info == {"name": "student", "repo": pt.info["repo"], "revision": None,
                       "engine": "onnxruntime", "parameters": pt.info["parameters"]}


def test_onnx_engine_without_published_files_explains_what_to_do(monkeypatch):
    monkeypatch.setitem(engines.ONNX_REVISIONS, "teacher", None)
    with pytest.raises(RuntimeError, match="CONTEXT_TEACHER_PATH"):
        OnnxEngine.load("teacher")


def test_onnx_engine_downloads_only_the_onnx_folder_at_the_pinned_commit(folders, tmp_path,
                                                                        monkeypatch):
    import shutil

    import huggingface_hub

    shutil.copytree(folders[1], tmp_path / "onnx")
    calls = []

    def fake_download(repo, *, revision, allow_patterns):
        calls.append((repo, revision, allow_patterns))
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    monkeypatch.setitem(engines.ONNX_REVISIONS, "student", "abc123")
    engine = OnnxEngine.load("student")
    assert calls == [(engines.MODELS["student"][0], "abc123", ["onnx/*"])]
    assert engine.info["revision"] == "abc123" and engine.info["engine"] == "onnxruntime"


def test_onnx_engine_rejects_a_pytorch_folder(folders):
    with pytest.raises(FileNotFoundError, match="model.onnx"):
        OnnxEngine.load("student", local_path=str(folders[0]))


def test_app_with_onnx_engine_never_imports_torch(folders):
    """The service as the ONNX Runtime image runs it: settings -> engines, no torch."""
    code = ("import sys, json\n"
            "from clinical_insights.serve.engines import load_engines\n"
            "from clinical_insights.serve.settings import Settings\n"
            f"s = Settings(models=('student',), local_paths={{'student': {str(folders[1])!r}}}, "
            "threads=1)\n"
            f"load_engines(s)['student'].predict({items()!r})\n"
            "print(json.dumps('torch' in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True).stdout.strip().splitlines()[-1]
    assert out == "false"


def test_prepare_writes_the_evidence_next_to_the_model(folders, tmp_path):
    dev = [{**it, "id": f"x{k}", "label": "present"} for k, it in enumerate(items())]
    r = prepare("student", tmp_path / "student", dev, threads=1, local_path=str(folders[0]))
    saved = json.loads((tmp_path / "student" / "verification.json").read_text())
    assert saved == r and r["passed"] and r["labels_changed"] == 0 and r["n"] == 4
    assert r["sha256"] == json.loads((tmp_path / "student" / "onnx.json").read_text())["sha256"]
