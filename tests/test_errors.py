"""Error-analysis summary on synthetic predictions (no model, no data files)."""
from clinical_insights.context.errors import marked, summarise


def ex(i, label, pred, rules, conf, etype="Sign_symptom", mixed=False, cue=False):
    return {"id": f"d-E{i}", "label": label, "pred": pred, "rules_pred": rules,
            "confidence": conf, "entity_type": etype, "mixed": mixed, "standard_cue": cue,
            "sentence": "No fever.", "start": 3, "end": 8}


EXAMPLES = [ex(1, "absent", "absent", "absent", 0.999, cue=True),
            ex(2, "absent", "present", "absent", 0.995, mixed=True),       # model-only error
            ex(3, "present", "uncertain", "uncertain", 0.6, "Disease_disorder"),  # shared error
            ex(4, "present", "present", "absent", 0.999, mixed=True)]
CATS = {"d-E2": {"category": "missed_negation"}, "d-E3": {"category": "hedge_inconsistent"}}


def test_summary_counts_errors_agreement_and_categories():
    s = summarise("dev", EXAMPLES, CATS)
    assert (s["n"], s["errors"]) == (4, 2)
    assert s["agreement_with_rules"] == {"model right, rules right": 1,
                                         "model right, rules wrong": 1,
                                         "model wrong, rules right": 1,
                                         "model wrong, rules wrong": 1}
    assert s["categories"] == {"missed_negation": 1, "hedge_inconsistent": 1}
    assert s["uncategorised_errors"] == []
    assert s["by_subset"]["mixed_sentence"] == {"n": 2, "errors": 1, "error_rate": 0.5}
    assert s["by_entity_type"]["Disease_disorder"]["errors"] == 1
    assert s["confusion_gold_by_pred"]["absent"]["present"] == 1


def test_confidence_bins_and_missing_categories_are_reported():
    s = summarise("dev", EXAMPLES, {})
    assert s["uncategorised_errors"] == ["d-E2", "d-E3"]
    bins = {b["bin"]: b for b in s["confidence"]["reliability"]}
    assert bins["0.50-0.70"] == {"bin": "0.50-0.70", "n": 1, "accuracy": 0.0}
    assert bins["0.99-1.00"]["n"] == 3
    assert s["confidence"]["median_when_wrong"] == (0.995 + 0.6) / 2


def test_marked_brackets_the_entity():
    assert marked(EXAMPLES[0]) == "No [[fever]]."
