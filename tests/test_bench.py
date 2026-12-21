"""Experiment E helpers: int8 quantisation, timing, sizes. Tiny random BERT, CPU, seconds."""
import json

import pytest

torch = pytest.importorskip("torch")

from transformers import BertConfig, BertModel, BertTokenizerFast  # noqa: E402

from clinical_insights.context.bench import (  # noqa: E402
    int8_check,
    make_batches,
    measure,
    quantize_int8,
    sample,
    state_bytes,
)
from clinical_insights.context.inputs import E_END, E_START  # noqa: E402
from clinical_insights.context.model import MarkerClassifier, save_classifier  # noqa: E402

WORDS = ["the", "patient", "has", "cough", ".", "denies", "fever", "possible", "pneumonia"]


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    vocab = tmp_path_factory.mktemp("tok") / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]) + "\n")
    t = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    t.add_special_tokens({"additional_special_tokens": [E_START, E_END]})
    return t


def _model(tok, hidden=64):
    torch.manual_seed(0)
    enc = BertModel(BertConfig(vocab_size=len(tok), hidden_size=hidden, num_hidden_layers=2,
                               num_attention_heads=2, intermediate_size=4 * hidden,
                               max_position_embeddings=64), add_pooling_layer=False)
    return MarkerClassifier(enc).eval()


def _examples(n=12):
    base = [("The patient has cough .", "cough", "present"),
            ("Denies fever .", "fever", "absent"),
            ("possible pneumonia .", "pneumonia", "uncertain")]
    out = []
    for i in range(n):
        s, ent, lab = base[i % 3]
        out.append({"id": f"x{i}", "doc_id": f"d{i % 4}", "sentence": s,
                    "start": s.index(ent), "end": s.index(ent) + len(ent), "label": lab})
    return out


def test_int8_replaces_linear_layers_keeps_outputs_close_and_shrinks(tok):
    model = _model(tok)
    q = quantize_int8(model)
    kinds = {type(m).__module__ for m in q.modules() if type(m).__name__ == "Linear"}
    assert kinds == {"torch.ao.nn.quantized.dynamic.modules.linear"}
    assert type(model.head).__module__ == "torch.nn.modules.linear"  # original untouched
    (ids, mask, e_idx), = make_batches(tok, _examples(), 32)[0]
    with torch.inference_mode():
        a, b = model(ids, mask, e_idx), q(ids, mask, e_idx)
    assert (a - b).abs().max() < 0.1
    assert state_bytes(q) < state_bytes(model)


def test_sample_is_even_and_deterministic():
    xs = list(range(100))
    assert sample(xs, 4) == [0, 25, 50, 75]
    assert sample(xs, 200) == xs


def test_batches_pad_and_point_at_the_marker(tok):
    batches, mean_tokens = make_batches(tok, _examples(5), 2)
    assert [len(b[0]) for b in batches] == [2, 2, 1]
    e_id = tok.convert_tokens_to_ids(E_START)
    for ids, mask, e_idx in batches:
        assert ids.shape == mask.shape
        assert all(ids[r, e_idx[r]] == e_id for r in range(len(ids)))
    assert mean_tokens > 0


def test_measure_reports_speed_and_size(tok):
    r = measure(_model(tok), tok, _examples(), batch_sizes=(1, 4), repeats=2)
    assert r["params"] > 0 and r["weights_mb"] > 0
    for bs in (1, 4):
        assert len(r[f"batch{bs}"]["pass_seconds"]) == 2
        assert r[f"batch{bs}"]["ms_per_entity"] > 0


def test_int8_check_scores_both_precisions(tok, tmp_path):
    model_dir = tmp_path / "model"
    save_classifier(_model(tok), tok, model_dir, base_model="tiny", max_length=32)
    rows = [{**x, "split": "dev", "in_scope": True} for x in _examples()]
    rows.append({**rows[0], "id": "t0", "split": "test"})  # must never be read
    (tmp_path / "maccrobat_context.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "res" / "int8.json"
    r = int8_check(model_dir, tmp_path, out, threads=1)
    assert r["n"] == 12 and 0 <= r["agreement"]["same_label"] <= 12
    assert r["int8"]["weights_mb"] < r["fp32"]["weights_mb"]
    for prec in ("fp32", "int8"):
        lines = (tmp_path / "res" / f"int8_{prec}_dev_predictions.jsonl").read_text().splitlines()
        assert len(lines) == 12 and "t0" not in {json.loads(x)["id"] for x in lines}
