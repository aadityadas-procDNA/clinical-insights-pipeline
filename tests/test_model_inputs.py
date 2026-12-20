"""Entity marking, encoding and learning-curve sampling (no torch needed)."""
import pytest

from clinical_insights.context.inputs import (
    E_END,
    E_START,
    encode,
    learning_curve_subset,
    mark_entity,
)


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    from transformers import BertTokenizerFast
    words = ["the", "patient", "reported", "no", "recurrence", "of", "palpitations",
             "at", "follow", "-", "up", ".", "fever", "and"]
    path = tmp_path_factory.mktemp("tok") / "vocab.txt"
    path.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]) + "\n")
    tok = BertTokenizerFast(vocab_file=str(path), do_lower_case=True)
    tok.add_special_tokens({"additional_special_tokens": [E_START, E_END]})
    return tok


def test_mark_entity_wraps_the_span():
    s = "No recurrence of palpitations."
    assert mark_entity(s, 17, 29) == "No recurrence of [E] palpitations [/E]."


def test_encode_points_at_the_start_marker(tokenizer):
    s = "The patient reported no recurrence of palpitations at follow-up."
    x = encode(tokenizer, s, s.index("palpitations"), s.index("palpitations") + 12, max_length=64)
    assert x["input_ids"][x["e_index"]] == tokenizer.convert_tokens_to_ids(E_START)
    assert x["input_ids"][x["e_index"] + 1] == tokenizer.convert_tokens_to_ids("palpitations")
    assert len(x["input_ids"]) == len(x["attention_mask"])


def test_long_sentences_are_cropped_around_the_entity(tokenizer):
    s = "fever and " * 100 + "palpitations" + " and fever" * 100
    start = s.index("palpitations")
    x = encode(tokenizer, s, start, start + 12, max_length=32)
    assert len(x["input_ids"]) == 32
    assert x["input_ids"][0] == tokenizer.cls_token_id
    assert x["input_ids"][-1] == tokenizer.sep_token_id
    assert x["input_ids"][x["e_index"]] == tokenizer.convert_tokens_to_ids(E_START)
    assert tokenizer.convert_tokens_to_ids(E_END) in x["input_ids"]


def test_learning_curve_subsets_are_seeded_and_nested_by_seed():
    data = [{"id": str(i)} for i in range(1000)]
    a = learning_curve_subset(data, 50, seed=0)
    assert len(a) == 50 and a == learning_curve_subset(data, 50, seed=0)
    assert a != learning_curve_subset(data, 50, seed=1)
    # Same seed: the 50 are the first 50 of the 100, so a bigger budget only adds labels.
    assert [x["id"] for x in a] == [x["id"] for x in learning_curve_subset(data, 100, seed=0)[:50]]
    assert len(learning_curve_subset(data, 5000, seed=0)) == 1000
