"""Save -> load -> predict round trip of the context classifier, with a tiny
randomly initialised BERT so it runs offline in seconds."""
import pytest

torch = pytest.importorskip("torch")

from transformers import BertConfig, BertModel, BertTokenizerFast  # noqa: E402

from clinical_insights.context import LABELS  # noqa: E402
from clinical_insights.context.inputs import E_END, E_START, encode  # noqa: E402
from clinical_insights.context.model import (  # noqa: E402
    ContextClassifier,
    MarkerClassifier,
    save_classifier,
)

SENT = "The patient reported no recurrence of palpitations at follow-up."
SPAN = (SENT.index("palpitations"), SENT.index("palpitations") + len("palpitations"))


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    words = ["the", "patient", "reported", "no", "recurrence", "of", "palpitations",
             "at", "follow", "-", "up", ".", "fever"]
    vocab = tmp_path_factory.mktemp("tok") / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]) + "\n")
    tok = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    tok.add_special_tokens({"additional_special_tokens": [E_START, E_END]})
    torch.manual_seed(0)
    encoder = BertModel(BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=2,
                                   num_attention_heads=2, intermediate_size=64,
                                   max_position_embeddings=64), add_pooling_layer=False)
    model = MarkerClassifier(encoder).eval()
    out = tmp_path_factory.mktemp("model")
    save_classifier(model, tok, out, base_model="tiny-test-bert", max_length=32,
                    extra={"note": "test"})
    return model, tok, out


def test_saved_folder_has_safetensors_and_no_pickle(saved):
    _, _, out = saved
    names = {p.name for p in out.iterdir()}
    assert {"config.json", "model.safetensors", "tokenizer.json"} <= names
    assert not any(n.endswith((".pt", ".bin", ".pkl")) for n in names)


def test_loaded_model_reproduces_the_original_logits(saved):
    model, tok, out = saved
    clf = ContextClassifier.load(out, device="cpu")
    assert clf.labels == list(LABELS) and clf.config["note"] == "test"
    x = encode(tok, SENT, *SPAN, max_length=32)
    with torch.no_grad():
        want = model(torch.tensor([x["input_ids"]]), torch.tensor([x["attention_mask"]]),
                     torch.tensor([x["e_index"]])).softmax(-1)[0]
    got = clf.predict([{"sentence": SENT, "start": SPAN[0], "end": SPAN[1]}])[0]
    assert got["label"] == LABELS[int(want.argmax())]
    assert [got["scores"][lab] for lab in LABELS] == pytest.approx(want.tolist(), abs=1e-5)


def test_batches_with_padding_match_one_at_a_time(saved):
    _, _, out = saved
    clf = ContextClassifier.load(out, device="cpu")
    items = [{"sentence": SENT, "start": SPAN[0], "end": SPAN[1]},
             {"sentence": "No fever.", "start": 3, "end": 8}]
    together = clf.predict(items, batch_size=2)
    alone = [clf.predict([it])[0] for it in items]
    for a, b in zip(together, alone, strict=True):
        assert a["label"] == b["label"]
        assert a["scores"] == pytest.approx(b["scores"], abs=1e-5)


@pytest.mark.parametrize("start,end", [(-1, 3), (5, 5), (3, 999)])
def test_bad_spans_are_rejected(saved, start, end):
    clf = ContextClassifier.load(saved[2], device="cpu")
    with pytest.raises(ValueError, match="span"):
        clf.predict([{"sentence": "No fever.", "start": start, "end": end}])


def test_a_missing_local_folder_is_not_mistaken_for_a_hub_repo(tmp_path):
    with pytest.raises(FileNotFoundError):
        ContextClassifier.load(tmp_path / "nope")
    with pytest.raises(FileNotFoundError):
        ContextClassifier.load("/c/Users/someone/model")
