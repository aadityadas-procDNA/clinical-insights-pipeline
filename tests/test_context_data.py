"""Context-detection dataset: brat events/attributes -> (sentence, entity, label).

Offsets in fixtures are computed from the phrase (t_line), never hand-typed.
"""
import pytest

from clinical_insights.data.brat import Attribute, Event, parse_attributes, parse_events
from clinical_insights.data.maccrobat import (
    DISCONTINUOUS_TRIGGER,
    ZIP,
    build_examples,
    context_label,
    split_documents,
)


def t_line(tid, label, text, phrase, occurrence=0):
    """A brat T line for the `occurrence`-th match of `phrase` in `text`."""
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(phrase, start + 1)
    return f"{tid}\t{label} {start} {start + len(phrase)}\t{phrase}"


# ------------------------------------------------------------ brat E and A

def test_parse_events_reads_type_and_trigger():
    # Real MACCROBAT E lines carry a trailing space.
    assert parse_events("E1\tSign_symptom:T5 \nT5\tSign_symptom 0 4\tpain") == [
        Event("E1", "Sign_symptom", "T5")]


def test_parse_attributes_reads_name_target_value():
    ann = "A1\tPOLARITY E35 NEG\nA2\tTREND E7 INC\nE35\tSign_symptom:T66 "
    assert parse_attributes(ann) == [
        Attribute("A1", "POLARITY", "E35", "NEG"),
        Attribute("A2", "TREND", "E7", "INC"),
    ]


# ----------------------------------------------------------- label mapping

@pytest.mark.parametrize("polarity, label", [
    (None, "present"), ("POS", "present"),
    ("NEG", "absent"),
    ("UNCERTAIN", "uncertain"), ("MAYBE_POS", "uncertain"), ("MAYBE_NEG", "uncertain"),
])
def test_context_label_mapping(polarity, label):
    assert context_label(polarity) == label


def test_context_label_rejects_unknown_values():
    # Never silently fall back to "present": a new value must be a decision.
    with pytest.raises(ValueError):
        context_label("PROBABLY")


# -------------------------------------------------------------- examples

TEXT = ("A 28-year-old man presented with palpitations.\n"
        "He reported no recurrence of palpitations at follow-up.\n")


def ann_for(*extra):
    return "\n".join([
        t_line("T1", "Sign_symptom", TEXT, "palpitations", 0),
        "E1\tSign_symptom:T1 ",
        t_line("T2", "Sign_symptom", TEXT, "palpitations", 1),
        "E2\tSign_symptom:T2 ",
        t_line("T3", "Age", TEXT, "28-year-old"),  # not an event: no example
        *extra,
    ])


def test_examples_are_sentence_local_with_labels():
    examples, dropped = build_examples("doc1", TEXT, ann_for("A1\tPOLARITY E2 NEG"))
    assert dropped == []
    assert [(x["id"], x["label"], x["polarity"]) for x in examples] == [
        ("doc1-E1", "present", None), ("doc1-E2", "absent", "NEG")]
    second = examples[1]
    assert second["sentence"] == "He reported no recurrence of palpitations at follow-up."
    assert second["sentence"][second["start"]:second["end"]] == "palpitations"
    assert second["entity"] == "palpitations"
    assert second["entity_type"] == "Sign_symptom"
    assert second["doc_id"] == "doc1"


def test_trend_attributes_do_not_change_the_label():
    examples, _ = build_examples("doc1", TEXT, ann_for("A1\tTREND E1 INC"))
    assert examples[0]["label"] == "present"


def test_event_with_discontinuous_trigger_is_dropped_with_a_reason():
    ann = ann_for("T9\tSign_symptom 0 1;5 6\tA y", "E9\tSign_symptom:T9 ")
    examples, dropped = build_examples("doc1", TEXT, ann)
    assert "doc1-E9" not in [x["id"] for x in examples]
    assert dropped == [("doc1-E9", DISCONTINUOUS_TRIGGER)]


def test_two_polarity_values_on_one_event_is_an_error():
    with pytest.raises(ValueError):
        build_examples("doc1", TEXT, ann_for("A1\tPOLARITY E1 NEG", "A2\tPOLARITY E1 POS"))


def test_every_event_is_either_an_example_or_dropped():
    ann = ann_for("T9\tSign_symptom 0 1;5 6\tA y", "E9\tSign_symptom:T9 ")
    examples, dropped = build_examples("doc1", TEXT, ann)
    n_events = sum(1 for line in ann.splitlines() if line.startswith("E"))
    assert len(examples) + len(dropped) == n_events


# ------------------------------------------------------------------ split

DOCS = [f"d{i:03d}" for i in range(200)]


def test_split_sizes_are_disjoint_and_cover_everything():
    s = split_documents(DOCS, seed=42)
    assert [len(s[k]) for k in ("train", "dev", "test")] == [140, 30, 30]
    assert set(s["train"]) | set(s["dev"]) | set(s["test"]) == set(DOCS)
    assert not set(s["train"]) & set(s["test"])
    assert not set(s["dev"]) & (set(s["train"]) | set(s["test"]))


def test_split_is_deterministic_and_ignores_input_order():
    assert split_documents(DOCS, seed=42) == split_documents(DOCS[::-1], seed=42)
    assert split_documents(DOCS, seed=42) != split_documents(DOCS, seed=7)


# ------------------------------------------------- real data (if downloaded)

@pytest.mark.skipif(not ZIP.exists(), reason="raw data not downloaded")
def test_real_maccrobat_reconciles_with_the_annotation_counts():
    # 14,368 E lines; 19 have discontinuous triggers. POLARITY lines on kept
    # events: NEG 1,046; UNCERTAIN 151 + MAYBE_POS 47 + MAYBE_NEG 22 = 220.
    from collections import Counter

    from clinical_insights.data.maccrobat import read_documents
    labels, n_dropped = Counter(), 0
    for doc_id, text, ann in read_documents():
        xs, ds = build_examples(doc_id, text, ann)
        n_dropped += len(ds)
        for x in xs:
            assert x["sentence"][x["start"]:x["end"]] == x["entity"], x["id"]
            labels[x["label"]] += 1
    assert n_dropped == 19
    assert labels == {"present": 13083, "absent": 1046, "uncertain": 220}
