"""Summarise a learning curve against the rule baselines (dev split).

    uv run python -m clinical_insights.context.curve_report --model pubmedbert

Reads results/curve/<model>/n*_seed*.json and their dev predictions, and the
extended-ConText dev predictions (outputs/predictions/dev_context_extended.jsonl,
from evaluate.py). For every run: subset scores and a paired bootstrap against
extended ConText. Writes results/dev/curve_<model>.json.
"""
from __future__ import annotations

import argparse
import json
import statistics

from clinical_insights.context.evaluate import annotate_subsets, load, subset_scores
from clinical_insights.context.metrics import paired_bootstrap, report
from clinical_insights.paths import REPO_ROOT

BASELINE = "context_extended"


def main(model: str) -> dict:
    curve_dir = REPO_ROOT / "results" / "curve" / model
    dev = load("dev")
    annotate_subsets(dev)
    ids = [x["id"] for x in dev]
    base_path = REPO_ROOT / "outputs" / "predictions" / f"dev_{BASELINE}.jsonl"
    base = {r["id"]: r["pred"] for r in map(json.loads, base_path.open(encoding="utf-8"))}
    base_pred = [base[i] for i in ids]
    base_f1 = report([x["label"] for x in dev], base_pred)["macro_f1"]

    runs = []
    for path in sorted(curve_dir.glob("n*_seed*.json")):
        r = json.loads(path.read_text())
        preds_by_id = {p["id"]: p["pred"] for p in map(
            json.loads, (curve_dir / "predictions" / f"{path.stem}.jsonl").open())}
        pred = [preds_by_id[i] for i in ids]
        rep = report([x["label"] for x in dev], pred)
        assert abs(rep["macro_f1"] - r["dev"]["macro_f1"]) < 1e-9, path.name  # same scoring
        cmp = paired_bootstrap(dev, base_pred, pred)
        runs.append({"n_train": r["n_train"], "seed": r["seed"], "macro_f1": rep["macro_f1"],
                     "absent_f1": rep["per_label"]["absent"]["f1"],
                     "uncertain_f1": rep["per_label"]["uncertain"]["f1"],
                     "train_label_counts": r["train_label_counts"],
                     "best_epoch": r["best_epoch"], "epochs_run": len(r["history"]),
                     "subsets": subset_scores(dev, pred),
                     f"diff_vs_{BASELINE}": cmp["diff"], "diff_95ci": cmp["ci"]})
    runs.sort(key=lambda x: (x["n_train"], x["seed"]))

    by_size = []
    for n in sorted({x["n_train"] for x in runs}):
        f1s = [x["macro_f1"] for x in runs if x["n_train"] == n]
        wins = sum(x["diff_95ci"][0] > 0 for x in runs if x["n_train"] == n)
        losses = sum(x["diff_95ci"][1] < 0 for x in runs if x["n_train"] == n)
        by_size.append({"n_train": n, "mean_macro_f1": statistics.mean(f1s),
                        "min": min(f1s), "max": max(f1s), "seeds": len(f1s),
                        "seeds_clearly_better": wins, "seeds_clearly_worse": losses})
    out = {"model": model, "split": "dev", "baseline": BASELINE,
           "baseline_macro_f1": base_f1, "by_size": by_size, "runs": runs}
    out_path = REPO_ROOT / "results" / "dev" / f"curve_{model}.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n")

    print(f"{BASELINE} dev macro-F1: {base_f1:.3f}")
    print(f"{'n':>6} {'mean':>6} {'min':>6} {'max':>6}  seeds better / worse than {BASELINE} "
          "(paired 95% CI excludes 0)")
    for s in by_size:
        print(f"{s['n_train']:>6} {s['mean_macro_f1']:6.3f} {s['min']:6.3f} {s['max']:6.3f}  "
              f"{s['seeds_clearly_better']} / {s['seeds_clearly_worse']} of {s['seeds']}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="pubmedbert")
    main(ap.parse_args().model)
