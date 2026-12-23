"""The final-test scorer: verdict rule, comparisons and the --final guard."""
import pytest

from clinical_insights.context import distill_final
from clinical_insights.context.distill_final import MODELS, disagreements, score, verdict


@pytest.mark.parametrize("ci, expected", [
    ((0.001, 0.05), "non-inferior and better"),
    ((-0.029, 0.02), "non-inferior"),
    ((-0.029, -0.001), "non-inferior, but worse"),
    ((-0.08, -0.031), "inferior"),
    ((-0.031, 0.02), "inconclusive"),   # lower bound just below the margin
    ((-0.03, 0.0), "inconclusive"),     # on the margin is not above it
])
def test_verdict_follows_the_committed_rule(ci, expected):
    assert verdict(ci) == expected


def _data():
    test = [{"id": f"t{i}", "doc_id": f"d{i // 3}", "label": lab}
            for i, lab in enumerate(["present", "absent", "uncertain"] * 4)]
    negex = [{"id": f"n{i}", "doc_id": f"n{i}", "label": lab}
             for i, lab in enumerate(["present", "absent"] * 5)]
    return test, negex


def test_identical_predictions_are_non_inferior_with_a_zero_interval():
    test, negex = _data()
    gold = {"test": [x["label"] for x in test], "negex": [x["label"] for x in negex]}
    preds = {d: {m: list(g) for m in MODELS} for d, g in gold.items()}
    r = score(test, negex, preds, n_boot=200)
    for h in ("H1", "H2", "H3", "H4"):
        c = r["comparisons"][h]
        assert c["diff"] == 0 and c["diff_95ci"] == [0, 0]
        assert c["verdict"] == "non-inferior"
    assert r["comparisons"]["H1"]["primary"] and not r["comparisons"]["H3"]["primary"]
    assert r["datasets"]["test"]["clusters"] == 4
    assert r["datasets"]["test"]["models"]["student_fp32"]["same_label_as_reference"] == 12


def test_negex_counts_a_predicted_uncertain_as_present():
    test, negex = _data()
    gold_t = [x["label"] for x in test]
    gold_n = [x["label"] for x in negex]
    hedged = ["uncertain" if g == "present" else g for g in gold_n]
    preds = {"test": {m: list(gold_t) for m in MODELS},
             "negex": {m: (hedged if m == "student_fp32" else list(gold_n)) for m in MODELS}}
    r = score(test, negex, preds, n_boot=200)
    assert r["datasets"]["negex"]["models"]["student_fp32"]["macro_f1"] == 1.0
    assert r["datasets"]["negex"]["models"]["student_fp32"]["share_predicted_uncertain"] == 0.5
    assert r["comparisons"]["H3"]["diff"] == 0


def test_a_worse_student_gets_a_negative_difference():
    test, negex = _data()
    gold_t = [x["label"] for x in test]
    worse = ["present"] * len(gold_t)
    preds = {"test": {m: (worse if m == "student_int8" else list(gold_t)) for m in MODELS},
             "negex": {m: [x["label"] for x in negex] for m in MODELS}}
    r = score(test, negex, preds, n_boot=200)
    assert r["comparisons"]["H2"]["diff"] < -0.03
    assert r["comparisons"]["H2"]["verdict"] in {"inferior", "inconclusive"}


def test_main_refuses_without_final(tmp_path):
    with pytest.raises(SystemExit, match="--final"):
        distill_final.main(tmp_path, final=False)


def test_disagreements_count_who_matches_gold():
    xs = [{"id": f"t{i}", "doc_id": "d0" if i < 2 else "d1", "label": lab}
          for i, lab in enumerate(["uncertain", "uncertain", "present", "absent", "present"])]
    teacher = ["uncertain", "uncertain", "uncertain", "absent", "absent"]
    student = ["present", "uncertain", "present", "present", "uncertain"]  # last: both wrong
    d = disagreements(xs, teacher, student, patterns={"t0": "hedge_cue"})
    assert d["n_disagree"] == 4
    assert d["right"] == {"teacher": 2, "student": 1, "neither": 1}
    assert d["by_gold"]["uncertain"] == {"teacher": 1}
    assert d["by_pattern"] == {"hedge_cue": {"teacher": 1},
                               "unlabelled": {"student": 1, "teacher": 1, "neither": 1}}
    assert d["uncertain"]["predicted"] == {"teacher": 3, "student": 2}
    assert d["uncertain"]["predicted_and_gold"] == {"teacher": 2, "student": 1}
    assert d["docs_of_uncertain_misses_by_student"] == {"d0": 1}
