"""Mirror results/*.json into an MLflow tracking store, to browse and compare runs.

    uv run python -m clinical_insights.tracking          # sync results/ -> mlflow.db
    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

With a tracking server running (see README, "MLflow"), point the sync at it:

    $env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
    uv run python -m clinical_insights.tracking

Against a server (http/https URI) the experiment is created without an
artifact location, so the server picks one and proxies artifact uploads;
a remote client then never needs access to the server's disk.

Design: the committed results JSON files are the source of truth; MLflow is a
view rebuilt from them. Kaggle sessions are temporary and the tracking DB is
not committed, so logging only inside the training job would lose history.
Each run carries the source file's path and SHA-256: unchanged files are
skipped, changed files replace their run, so syncing is safe to repeat.

Kinds of runs (tag `kind`):
  rules        results/<split>/<method>.json from evaluate.py
  model_eval   the same, for a trained model scored by evaluate.py (pubmedbert)
  transformer  results/curve/<model>/n<size>_seed<seed>.json from train.py,
               with per-epoch dev macro-F1 and training loss as step metrics
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import mlflow

from clinical_insights.paths import REPO_ROOT

EXPERIMENT = "context-detection"
# evaluate.py methods that are trained models rather than rules (tag kind=model_eval)
MODEL_METHODS = {"pubmedbert"}


def _per_label(report: dict) -> dict[str, float]:
    out = {"macro_f1": report["macro_f1"], "accuracy": report["accuracy"]}
    for lab, v in report["per_label"].items():
        for k in ("precision", "recall", "f1"):
            out[f"{lab}_{k}"] = v[k]
    return out


def _rule_run(r: dict) -> tuple[str, dict, dict, dict]:
    metrics = _per_label(r)
    if "macro_f1_95ci" in r:
        metrics["macro_f1_ci_low"], metrics["macro_f1_ci_high"] = r["macro_f1_95ci"]
    for name, sub in r.get("subsets", {}).items():
        for k, v in sub.items():
            if k != "n":
                metrics[f"{name}.{k}"] = v
    params = {"method": r["method"], "description": r.get("description", ""),
              "split": r["split"], "n_eval": r["n"]}
    kind = "model_eval" if r["method"] in MODEL_METHODS else "rules"
    return f"{r['method']} [{r['split']}]", params, metrics, {"kind": kind}


def _curve_run(r: dict) -> tuple[str, dict, dict, dict]:
    params = {"model": r["model"], "n_train": r["n_train"], "seed": r["seed"],
              "epochs_planned": r["epochs_planned"], "best_epoch": r["best_epoch"],
              **{f"train_{k}": v for k, v in r["train_label_counts"].items()},
              **{k: v for k, v in r["config"].items() if k != "model"}}
    metrics = {**_per_label(r["dev"]), "seconds": r["seconds"]}
    tags = {"kind": "transformer", "split": "dev",
            **{f"env.{k}": str(v) for k, v in r.get("env", {}).items()}}
    name = f"{r['model'].split('/')[-1]} n={r['n_train']} seed={r['seed']}"
    return name, params, metrics, tags


def _sources(results_dir: Path):
    for path in sorted(results_dir.glob("*/*.json")):
        # compare_*/curve_* are summaries across runs, not runs themselves.
        if path.parent.name in ("train", "dev", "test") and not path.name.startswith(
                ("compare_", "curve_")):
            yield path, _rule_run
    for path in sorted(results_dir.glob("curve/*/n*_seed*.json")):
        yield path, _curve_run


def is_server(tracking_uri: str) -> bool:
    return tracking_uri.startswith(("http://", "https://", "databricks"))


def sync(results_dir: Path, tracking_uri: str, artifact_dir: Path | None) -> dict[str, int]:
    """artifact_dir: local folder for artifacts with a file/sqlite store; None lets the
    tracking server choose (required for a remote server)."""
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient(tracking_uri)
    exp = client.get_experiment_by_name(EXPERIMENT)
    location = None if artifact_dir is None else (artifact_dir / EXPERIMENT).resolve().as_uri()
    exp_id = exp.experiment_id if exp else client.create_experiment(
        EXPERIMENT, artifact_location=location)
    existing = {r.data.tags.get("source_file"): r
                for r in client.search_runs([exp_id], max_results=10_000)}
    counts = {"logged": 0, "skipped": 0}
    for path, build in _sources(results_dir):
        text = path.read_text(encoding="utf-8")
        sha = hashlib.sha256(text.encode()).hexdigest()
        key = path.relative_to(results_dir).as_posix()
        old = existing.get(key)
        # Skip only complete, up-to-date runs; one left RUNNING by a crash is redone.
        if (old is not None and old.data.tags.get("source_sha256") == sha
                and old.info.status == "FINISHED"):
            counts["skipped"] += 1
            continue
        if old is not None:
            client.delete_run(old.info.run_id)
        record = json.loads(text)
        name, params, metrics, tags = build(record)
        build_info = path.parent / "BUILD_INFO.json"  # Kaggle runs: commit of the code
        if build_info.exists():
            tags["git_commit"] = json.loads(build_info.read_text())["git_commit"]
        with mlflow.start_run(experiment_id=exp_id, run_name=name):
            mlflow.set_tags({**tags, "source_file": key, "source_sha256": sha})
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            for h in record.get("history", []):
                mlflow.log_metric("dev_macro_f1_by_epoch", h["dev_macro_f1"], step=h["epoch"])
                mlflow.log_metric("train_loss_by_epoch", h["train_loss"], step=h["epoch"])
            mlflow.log_dict(record, f"source/{path.name}")
        counts["logged"] += 1
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    ap.add_argument("--uri", default=os.environ.get(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}"),
        help="tracking store; default $MLFLOW_TRACKING_URI, else the local mlflow.db")
    ap.add_argument("--artifacts", type=Path, default=REPO_ROOT / "mlartifacts",
                    help="artifact folder for a local store (ignored for a server)")
    args = ap.parse_args()
    # MLflow prints emoji run links; a Windows console or pipe (cp1252) cannot encode them.
    sys.stdout.reconfigure(errors="replace")
    print(f"syncing {args.results} -> {args.uri}")
    print(sync(args.results, args.uri, None if is_server(args.uri) else args.artifacts))
