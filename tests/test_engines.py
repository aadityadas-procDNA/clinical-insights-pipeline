"""PyTorchEngine on a tiny randomly initialised model saved in the published format:
the real engine code, offline, in seconds."""
import pytest

torch = pytest.importorskip("torch")

from transformers import BertConfig, BertModel, BertTokenizerFast  # noqa: E402

from clinical_insights.context.inputs import E_END, E_START  # noqa: E402
from clinical_insights.context.model import (  # noqa: E402
    ContextClassifier,
    MarkerClassifier,
    save_classifier,
)
from clinical_insights.serve.engines import PyTorchEngine  # noqa: E402

SENT = "the patient denied chest pain ."


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    words = ["the", "patient", "denied", "chest", "pain", "."]
    vocab = tmp_path_factory.mktemp("tok") / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]) + "\n")
    tok = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    tok.add_special_tokens({"additional_special_tokens": [E_START, E_END]})
    torch.manual_seed(0)
    encoder = BertModel(BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=2,
                                   num_attention_heads=2, intermediate_size=64,
                                   max_position_embeddings=64), add_pooling_layer=False)
    out = tmp_path_factory.mktemp("model")
    save_classifier(MarkerClassifier(encoder).eval(), tok, out, base_model="tiny-test-bert",
                    max_length=32)
    return out


def test_engine_matches_the_classifier_and_describes_itself(folder):
    engine = PyTorchEngine.load("student", local_path=str(folder))
    items = [{"sentence": SENT, "start": 19, "end": 29}, {"sentence": SENT, "start": 4, "end": 11}]
    assert engine.predict(items) == ContextClassifier.load(folder, device="cpu").predict(items)
    info = engine.info
    assert info["name"] == "student" and info["engine"] == "pytorch"
    assert info["revision"] is None  # a local folder, not a pinned Hub commit
    assert info["parameters"] == sum(p.numel() for p in engine.clf.model.parameters()) > 0


def test_engine_downloads_the_whole_repo_at_the_pinned_commit(folder, monkeypatch):
    import huggingface_hub

    from clinical_insights.serve.settings import MODELS
    calls = []

    def fake_download(repo, *, revision):  # no allow_patterns: every file of that commit
        calls.append((repo, revision))
        return str(folder)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    engine = PyTorchEngine.load("student")
    assert calls == [MODELS["student"]]
    assert engine.info["revision"] == MODELS["student"][1]
