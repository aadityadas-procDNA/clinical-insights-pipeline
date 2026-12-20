"""Span perturbations for the boundary-shift robustness test."""
import pytest

from clinical_insights.context.robustness import PERTURBATIONS, perturb

S = "The patient had no chest pain, and fever resolved."
START, END = S.index("chest pain"), S.index("chest pain") + len("chest pain")


def span(kind):
    s, e, applied = perturb(S, START, END, kind)
    return S[s:e], applied


def test_gold_is_unchanged():
    assert span("gold") == ("chest pain", False)


@pytest.mark.parametrize("kind,want", [
    ("left+1", "no chest pain"),           # swallows the negation cue
    ("left+2", "had no chest pain"),
    ("right+1", "chest pain, and"),       # skips punctuation, never ends on it
    ("right+2", "chest pain, and fever"),
    ("both+1", "no chest pain, and"),
    ("trim_first", "pain"),
    ("trim_last", "chest"),
])
def test_perturbations(kind, want):
    assert span(kind) == (want, True)


def test_single_word_spans_cannot_be_trimmed():
    s = S.index("fever")
    assert perturb(S, s, s + 5, "trim_first") == (s, s + 5, False)
    assert perturb(S, s, s + 5, "trim_last") == (s, s + 5, False)


def test_extension_stops_at_the_sentence_edge():
    assert perturb(S, 0, 3, "left+1") == (0, 3, False)        # "The" is the first word
    end = S.index("resolved")
    got = perturb(S, end, end + len("resolved"), "right+2")
    assert got == (end, end + len("resolved"), False)


def test_partial_extension_counts_as_applied():
    s = S.index("patient")
    assert perturb(S, s, s + 7, "left+2") == (0, s + 7, True)  # only one word available


def test_every_named_perturbation_is_supported():
    for kind in PERTURBATIONS:
        perturb(S, START, END, kind)


def test_context_handles_spans_that_share_a_token():
    # "U" and "S" are character-disjoint but expand to the same spaCy token "U.S.";
    # perturbed spans create such overlaps, which used to crash doc.ents.
    from clinical_insights.context.rules import ConTextBaseline
    s = "No U.S. findings were seen."
    xs = [{"doc_id": "d", "sentence": s, "start": 3, "end": 4, "entity_type": "Sign_symptom"},
          {"doc_id": "d", "sentence": s, "start": 5, "end": 6, "entity_type": "Sign_symptom"}]
    assert ConTextBaseline().predict(xs) == ["absent", "absent"]
