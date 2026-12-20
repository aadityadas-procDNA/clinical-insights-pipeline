"""Results JSON -> MLflow runs: correct contents, and re-running is idempotent."""
import json

import pytest

mlflow = pytest.importorskip("mlflow")

from clinical_insights.tracking import is_server, sync  # noqa: E402

RULE = {"method": "context", "description": "context_default", "split": "dev", "n": 10,
        "accuracy": 0.9, "macro_f1": 0.6, "macro_f1_95ci": [0.5, 0.7],
        "per_label": {lab: {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 3}
                      for lab in ("present", "absent", "uncertain")},
        "subsets": {"mixed_sentence": {"n": 4, "macro_f1": 0.4, "absent_recall": 0.5,
                                       "absent_support": 2}}}
CURVE = {"n_train": 50, "seed": 0, "model": "some/bert",
         "train_label_counts": {"present": 46, "absent": 4, "uncertain": 0},
         "config": {"lr": 3e-5, "batch_size": 16}, "epochs_planned": 30, "best_epoch": 7,
         "dev": {"n": 10, "accuracy": 0.9, "macro_f1": 0.42,
                 "per_label": RULE["per_label"]},
         "history": [{"epoch": 1, "train_loss": 0.9, "dev_macro_f1": 0.3},
                     {"epoch": 2, "train_loss": 0.5, "dev_macro_f1": 0.42}],
         "seconds": 12.0, "env": {"torch": "2.x", "device": "T4"}}


@pytest.fixture
def results(tmp_path):
    (tmp_path / "results" / "dev").mkdir(parents=True)
    (tmp_path / "results" / "dev" / "context.json").write_text(json.dumps(RULE))
    (tmp_path / "results" / "dev" / "compare_a_vs_b.json").write_text("{}")  # not a run
    (tmp_path / "results" / "dev" / "curve_pubmedbert.json").write_text("{}")  # not a run
    (tmp_path / "results" / "curve" / "pubmedbert").mkdir(parents=True)
    curve = tmp_path / "results" / "curve" / "pubmedbert"
    (curve / "n50_seed0.json").write_text(json.dumps(CURVE))
    (curve / "BUILD_INFO.json").write_text('{"git_commit": "abc123"}')  # not a run
    return tmp_path


def test_sync_logs_rules_and_curve_runs_once(results):
    uri = f"sqlite:///{results / 'mlflow.db'}"
    assert sync(results / "results", uri, results / "mlartifacts") == {"logged": 2, "skipped": 0}
    assert sync(results / "results", uri, results / "mlartifacts") == {"logged": 0, "skipped": 2}

    client = mlflow.MlflowClient(uri)
    exp = client.get_experiment_by_name("context-detection")
    runs = {r.data.tags["kind"]: r for r in client.search_runs([exp.experiment_id])}
    assert runs["rules"].data.metrics["macro_f1"] == 0.6
    assert runs["rules"].data.params["split"] == "dev"
    bert = runs["transformer"]
    assert bert.data.params["n_train"] == "50" and bert.data.metrics["macro_f1"] == 0.42
    history = client.get_metric_history(bert.info.run_id, "dev_macro_f1_by_epoch")
    assert [(m.step, m.value) for m in history] == [(1, 0.3), (2, 0.42)]
    assert bert.data.tags["git_commit"] == "abc123"


def test_a_changed_result_file_replaces_its_run(results):
    uri = f"sqlite:///{results / 'mlflow.db'}"
    sync(results / "results", uri, results / "mlartifacts")
    changed = {**RULE, "macro_f1": 0.65}
    (results / "results" / "dev" / "context.json").write_text(json.dumps(changed))
    assert sync(results / "results", uri, results / "mlartifacts") == {"logged": 1, "skipped": 1}
    client = mlflow.MlflowClient(uri)
    exp = client.get_experiment_by_name("context-detection")
    rules = [r for r in client.search_runs([exp.experiment_id]) if r.data.tags["kind"] == "rules"]
    assert [r.data.metrics["macro_f1"] for r in rules] == [0.65]


def test_server_uris_let_the_server_choose_the_artifact_location():
    assert is_server("http://127.0.0.1:5000") and is_server("https://dagshub.com/u/r.mlflow")
    assert is_server("databricks")
    assert not is_server("sqlite:///C:/repo/mlflow.db") and not is_server("file:///tmp/mlruns")


def test_a_run_left_unfinished_by_a_crash_is_redone(results):
    uri = f"sqlite:///{results / 'mlflow.db'}"
    sync(results / "results", uri, results / "mlartifacts")
    client = mlflow.MlflowClient(uri)
    exp = client.get_experiment_by_name("context-detection")
    rule = next(r for r in client.search_runs([exp.experiment_id])
                if r.data.tags["kind"] == "rules")
    client.update_run(rule.info.run_id, status="RUNNING")  # as if the process died mid-run
    assert sync(results / "results", uri, results / "mlartifacts") == {"logged": 1, "skipped": 1}
    statuses = [r.info.status for r in client.search_runs([exp.experiment_id])]
    assert statuses == ["FINISHED", "FINISHED"]
