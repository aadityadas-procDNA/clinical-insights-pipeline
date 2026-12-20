"""Metrics, scope rule and baselines for context detection."""
import pytest

from clinical_insights.context.metrics import bootstrap_macro_f1, report
from clinical_insights.context.rules import ConTextBaseline, MajorityBaseline
from clinical_insights.data.maccrobat import out_of_scope_types

# ----------------------------------------------------------------- metrics


def test_report_matches_a_hand_calculation():
    gold = ["present", "present", "absent", "absent", "uncertain"]
    pred = ["present", "absent", "absent", "present", "uncertain"]
    r = report(gold, pred)
    # present: tp 1, fp 1, fn 1 -> P = R = F1 = 0.5; absent: same; uncertain: perfect.
    assert r["per_label"]["present"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2}
    assert r["per_label"]["absent"]["f1"] == 0.5
    assert r["per_label"]["uncertain"]["f1"] == 1.0
    assert r["macro_f1"] == pytest.approx((0.5 + 0.5 + 1.0) / 3)
    assert r["accuracy"] == pytest.approx(3 / 5)


def test_a_label_never_predicted_scores_zero_not_an_error():
    r = report(["present", "absent"], ["present", "present"])
    assert r["per_label"]["absent"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1}
    assert r["per_label"]["uncertain"]["support"] == 0


def test_bootstrap_resamples_documents_and_is_reproducible():
    examples = [{"doc_id": f"d{i // 4}", "label": lab}
                for i, lab in enumerate(["present", "absent", "present", "uncertain"] * 10)]
    pred = [x["label"] if i % 3 else "present" for i, x in enumerate(examples)]
    point = report([x["label"] for x in examples], pred)["macro_f1"]
    lo, hi = bootstrap_macro_f1(examples, pred, n=300, seed=0)
    assert lo <= point <= hi
    assert (lo, hi) == bootstrap_macro_f1(examples, pred, n=300, seed=0)


# -------------------------------------------------------------- scope rule


def test_scope_is_decided_on_train_only():
    examples = [
        {"split": "train", "entity_type": "Sign_symptom", "label": "absent"},
        {"split": "train", "entity_type": "Date", "label": "present"},
        # Negated only in test: must NOT bring Lab_value into scope.
        {"split": "train", "entity_type": "Lab_value", "label": "present"},
        {"split": "test", "entity_type": "Lab_value", "label": "absent"},
    ]
    assert out_of_scope_types(examples) == ["Date", "Lab_value"]


# --------------------------------------------------------------- baselines


def ex(sentence, entity, occurrence=0, doc="d1"):
    start = -1
    for _ in range(occurrence + 1):
        start = sentence.index(entity, start + 1)
    return {"doc_id": doc, "sentence": sentence, "start": start,
            "end": start + len(entity), "entity": entity}


def test_majority_always_says_present():
    assert MajorityBaseline().predict([ex("No fever.", "fever")]) == ["present"]


def test_context_negation_uncertainty_and_plain_mentions():
    s1 = "The patient denies chest pain and has no cough."
    s2 = "Findings were consistent with possible pneumonia."
    s3 = "She presented with fever."
    preds = ConTextBaseline().predict(
        [ex(s1, "cough"), ex(s2, "pneumonia"), ex(s3, "fever")])
    assert preds == ["absent", "uncertain", "present"]


def test_context_handles_overlapping_entities_in_one_sentence():
    # MACCROBAT has identical-offset events (e.g. Disease_disorder + Sign_symptom);
    # spaCy forbids overlapping doc.ents, so they must be processed separately.
    s = "There was no hemoptysis."
    preds = ConTextBaseline().predict([ex(s, "hemoptysis"), ex(s, "hemoptysis")])
    assert preds == ["absent", "absent"]
