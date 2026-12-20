"""Mirror results/*.json into a Weights & Biases (CoreWeave Forge) project.

    $env:WANDB_BASE_URL = "https://api.forge.coreweave.com"
    uv run python -m clinical_insights.tracking_wandb --entity <team> --project <project>

The W&B counterpart of tracking.py (MLflow): the committed results JSON is the
source of truth and W&B is a view of it. New training runs log to W&B live
(train.py --wandb-project) and record the run id in their JSON; those files are
skipped here, so nothing is logged twice. Every other file gets a run whose id
is derived from its path and content: unchanged files are skipped, and a
changed file's old run is deleted and replaced.

Summary keys match the live runs, so old and new runs share charts:
  final/<split>_macro_f1, final/<split>_<label>_f1   scores as reported
  n_train                                            0 for the rule baselines
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from clinical_insights.paths import REPO_ROOT

# Pure helpers below need no wandb; only push() imports it.


def wandb_summary(report: dict, split: str) -> dict[str, float]:
    out = {f"final/{split}_macro_f1": report["macro_f1"]}
    for lab, v in report["per_label"].items():
        out[f"final/{split}_{lab}_f1"] = v["f1"]
    return out


def _run_id(key: str, sha: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:8] + sha[:8]


def payloads(results_dir: Path) -> list[dict]:
    """One W&B run description per results file that was not logged live."""
    from clinical_insights.tracking import MODEL_METHODS, _sources

    out = []
    for path, _ in _sources(results_dir):
        text = path.read_text(encoding="utf-8")
        r = json.loads(text)
        if "wandb" in r:  # logged live by train.py
            continue
        sha = hashlib.sha256(text.encode()).hexdigest()
        key = path.relative_to(results_dir).as_posix()
        common = {"id": _run_id(key, sha), "source_file": key, "source_sha256": sha}
        if "n_train" in r:  # a training run (results/curve/<model>/n*_seed*.json)
            build = path.parent / "BUILD_INFO.json"
            out.append({**common, "name": path.stem, "group": f"n{r['n_train']}",
                        "job_type": "learning-curve",
                        "tags": [r["model"].split("/")[-1],
                                 f"patience{r['config'].get('patience')}", "backfill"],
                        "config": {**r["config"], "n_train": r["n_train"], "seed": r["seed"],
                                   "train_label_counts": r["train_label_counts"],
                                   "env": r.get("env", {}),
                                   "git_commit": json.loads(build.read_text())["git_commit"]
                                   if build.exists() else None},
                        "history": [{"epoch": h["epoch"], "train_loss": h["train_loss"],
                                     "dev/macro_f1": h["dev_macro_f1"]} for h in r["history"]],
                        "summary": wandb_summary(r["dev"], "dev") | {
                            "best_epoch": r["best_epoch"], "n_train": r["n_train"]}})
        else:  # a rule baseline (results/<split>/<method>.json)
            kind = "model_eval" if r["method"] in MODEL_METHODS else "rules"
            out.append({**common, "name": f"{r['method']} [{r['split']}]", "group": kind,
                        "job_type": kind, "tags": [kind, r["split"], "backfill"],
                        "config": {"method": r["method"], "split": r["split"],
                                   "description": r.get("description", ""), "n_eval": r["n"]},
                        "history": [],
                        "summary": wandb_summary(r, r["split"]) | {"n_train": 0}})
    return out


def push(results_dir: Path, entity: str | None, project: str) -> dict[str, int]:
    import wandb

    api = wandb.Api(timeout=60)
    entity = entity or api.default_entity
    existing = {}
    for run in api.runs(f"{entity}/{project}"):
        src = run.config.get("source_file")
        if src:
            existing.setdefault(src, []).append(run)
    counts = {"logged": 0, "skipped": 0, "replaced": 0}
    for p in payloads(results_dir):
        old = existing.get(p["source_file"], [])
        if any(run.id == p["id"] for run in old):
            counts["skipped"] += 1
            continue
        for run in old:  # same file, different content: replace
            run.delete()
            counts["replaced"] += 1
        run = wandb.init(entity=entity, project=project, id=p["id"], name=p["name"],
                         group=p["group"], job_type=p["job_type"], tags=p["tags"],
                         config={**p["config"], "source_file": p["source_file"],
                                 "source_sha256": p["source_sha256"]},
                         reinit="finish_previous")
        for h in p["history"]:
            run.log(h, step=h["epoch"])
        run.summary.update(p["summary"])
        run.finish()
        counts["logged"] += 1
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    ap.add_argument("--entity", help="W&B team or user (default: the account default)")
    ap.add_argument("--project", default="clinical-insights-pipeline")
    args = ap.parse_args()
    print(push(args.results, args.entity, args.project))
