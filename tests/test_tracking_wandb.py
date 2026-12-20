"""results JSON -> W&B run descriptions (no network: push() is not called)."""
import json

import pytest

from clinical_insights.tracking_wandb import payloads, wandb_summary

pytest.importorskip("mlflow")  # payloads() reuses tracking._sources

PER_LABEL = {lab: {"precision": 0.5, "recall": 0.5, "f1": f1, "support": 3}
             for lab, f1 in (("present", 0.9), ("absent", 0.6), ("uncertain", 0.3))}
RULE = {"method": "context", "description": "default", "split": "dev", "n": 10,
        "accuracy": 0.9, "macro_f1": 0.6, "per_label": PER_LABEL}
CURVE = {"n_train": 50, "seed": 1, "model": "org/some-bert",
         "train_label_counts": {"present": 46, "absent": 4, "uncertain": 0},
         "config": {"lr": 3e-5, "patience": 5}, "epochs_planned": 30, "best_epoch": 2,
         "dev": {"n": 10, "accuracy": 0.9, "macro_f1": 0.42, "per_label": PER_LABEL},
         "history": [{"epoch": 1, "train_loss": 0.9, "dev_macro_f1": 0.3},
                     {"epoch": 2, "train_loss": 0.5, "dev_macro_f1": 0.42}],
         "seconds": 1.0, "env": {"device": "T4"}}


@pytest.fixture
def results(tmp_path):
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev" / "context.json").write_text(json.dumps(RULE))
    (tmp_path / "dev" / "curve_pubmedbert.json").write_text("{}")  # summary, not a run
    curve = tmp_path / "curve" / "bert"
    curve.mkdir(parents=True)
    (curve / "n50_seed1.json").write_text(json.dumps(CURVE))
    (curve / "n50_seed2.json").write_text(json.dumps(
        {**CURVE, "seed": 2, "wandb": {"run_id": "abc", "url": "u"}}))  # logged live
    (curve / "BUILD_INFO.json").write_text('{"git_commit": "c0ffee"}')
    return tmp_path


def test_summary_keys_are_shared_by_live_and_backfilled_runs():
    s = wandb_summary({"macro_f1": 0.6, "per_label": PER_LABEL}, "dev")
    assert s == {"final/dev_macro_f1": 0.6, "final/dev_present_f1": 0.9,
                 "final/dev_absent_f1": 0.6, "final/dev_uncertain_f1": 0.3}


def test_payloads_skip_live_runs_and_describe_the_rest(results):
    by_name = {p["name"]: p for p in payloads(results)}
    assert set(by_name) == {"context [dev]", "n50_seed1"}
    curve = by_name["n50_seed1"]
    assert curve["group"] == "n50" and curve["config"]["git_commit"] == "c0ffee"
    assert [h["dev/macro_f1"] for h in curve["history"]] == [0.3, 0.42]
    assert curve["summary"]["final/dev_macro_f1"] == 0.42 and curve["summary"]["n_train"] == 50
    rule = by_name["context [dev]"]
    assert rule["group"] == "rules" and rule["summary"]["n_train"] == 0


def test_run_ids_follow_path_and_content(results):
    first = {p["source_file"]: p["id"] for p in payloads(results)}
    assert first == {p["source_file"]: p["id"] for p in payloads(results)}  # deterministic
    (results / "dev" / "context.json").write_text(json.dumps({**RULE, "macro_f1": 0.65}))
    second = {p["source_file"]: p["id"] for p in payloads(results)}
    assert second["dev/context.json"] != first["dev/context.json"]
    assert second["curve/bert/n50_seed1.json"] == first["curve/bert/n50_seed1.json"]
