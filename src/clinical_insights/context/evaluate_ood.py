"""Score the frozen methods on the out-of-domain sets (phase 4).

    uv run python -m clinical_insights.context.evaluate_ood

Nothing is tuned: every method is used exactly as frozen for the final test.

NegEx (clinical, gold, labels present / absent only). Three-label macro-F1
would punish any 'uncertain' prediction against a label set that has none, so
the headline is binary macro-F1 over present / absent, with a predicted
'uncertain' counted as not negated (-> present), plus absent precision /
recall / F1 and the share of 'uncertain' predictions. Each sentence is its
own bootstrap cluster (the file has no report ids).

BioScope abstracts (scientific, SILVER labels from gold scopes). Three-label
macro-F1 against the silver labels, document-level bootstrap. A hand audit
(results/ood/bioscope_silver_audit.csv) found the silver absent / uncertain
labels match entity-level judgement only 5/20 and 7/20 times, so these scores
measure agreement with BioScope's scope convention, not accuracy; agreement
with the 60 judged labels is reported alongside.

Writes results/ood/scores.json (aggregates only; NegEx text is never written
outside data/).
"""
from __future__ import annotations

import csv
import json
from collections.abc import Sequence

from clinical_insights.context import LABELS
from clinical_insights.context.evaluate import METHODS
from clinical_insights.context.metrics import bootstrap_macro_f1, paired_bootstrap, report
from clinical_insights.paths import PROCESSED_DIR, REPO_ROOT

OUT = REPO_ROOT / "results" / "ood"
EVAL_METHODS = ("majority", "context", "context_extended", "pubmedbert")
BINARY = ("present", "absent")


def load(name: str) -> list[dict]:
    path = PROCESSED_DIR / f"ood_{name}.jsonl"
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def to_binary(pred: Sequence[str]) -> list[str]:
    return ["absent" if p == "absent" else "present" for p in pred]


def score_negex(examples: list[dict], preds: dict[str, list[str]]) -> dict:
    out = {}
    gold = [x["label"] for x in examples]
    for name, pred in preds.items():
        b = to_binary(pred)
        r = report(gold, b, BINARY)
        lo, hi = bootstrap_macro_f1(examples, b, labels=BINARY)
        out[name] = {"binary_macro_f1": r["macro_f1"], "binary_macro_f1_95ci": [lo, hi],
                     "accuracy": r["accuracy"], "absent": r["per_label"]["absent"],
                     "share_predicted_uncertain": sum(p == "uncertain" for p in pred) / len(pred)}
    cmp_ = paired_bootstrap(examples, to_binary(preds["context_extended"]),
                            to_binary(preds["pubmedbert"]), labels=BINARY)
    return {"n": len(examples), "labels": dict(_count(gold)), "methods": out,
            "pubmedbert_minus_context_extended": {"diff": cmp_["diff"], "ci": cmp_["ci"]}}


def score_bioscope(examples: list[dict], preds: dict[str, list[str]], audit: dict) -> dict:
    out = {}
    gold = [x["label"] for x in examples]
    pos = {x["id"]: i for i, x in enumerate(examples)}
    for name, pred in preds.items():
        r = report(gold, pred)
        lo, hi = bootstrap_macro_f1(examples, pred)
        judged = [(row["judged_label"], pred[pos[i]]) for i, row in audit.items()]
        out[name] = {"macro_f1_vs_silver": r["macro_f1"], "macro_f1_95ci": [lo, hi],
                     "per_label_f1": {lab: v["f1"] for lab, v in r["per_label"].items()},
                     "predicted": dict(_count(pred)),
                     "audit_agreement_with_judged": sum(j == p for j, p in judged) / len(judged),
                     "audit_agreement_with_silver": sum(
                         row["silver_label"] == pred[pos[i]] for i, row in audit.items())
                     / len(audit)}
    cmp_ = paired_bootstrap(examples, preds["context_extended"], preds["pubmedbert"])
    return {"n": len(examples), "documents": len({x["doc_id"] for x in examples}),
            "labels": dict(_count(gold)), "audit_n": len(audit), "methods": out,
            "pubmedbert_minus_context_extended": {"diff": cmp_["diff"], "ci": cmp_["ci"]}}


def _cached(dataset: str, method: str):
    return REPO_ROOT / "outputs" / "predictions" / f"ood_{dataset}_{method}.jsonl"


def _count(xs):
    from collections import Counter
    return sorted(Counter(xs).items(), key=lambda kv: LABELS.index(kv[0]))


def main(predict_only: Sequence[str] | None = None) -> dict:
    with (OUT / "bioscope_silver_audit.csv").open(encoding="utf-8", newline="") as f:
        audit = {row["id"]: row for row in csv.DictReader(f)}
    data = {"negex": load("negex"), "bioscope": load("bioscope")}
    preds: dict[str, dict[str, list[str]]] = {d: {} for d in data}
    for name in predict_only or EVAL_METHODS:
        # Predictions are cached per (dataset, method), so an interrupted run resumes
        # instead of starting over (the cache holds ids and labels only, under outputs/).
        todo = [d for d in data if not _cached(d, name).exists()]
        model = METHODS[name]() if todo else None
        for d, xs in data.items():
            path = _cached(d, name)
            if d in todo:
                pred = model.predict(xs)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".part")
                tmp.write_text("".join(json.dumps({"id": x["id"], "pred": p}) + "\n"
                                       for x, p in zip(xs, pred, strict=True)))
                tmp.replace(path)
            saved = {r["id"]: r["pred"] for r in map(json.loads, path.open(encoding="utf-8"))}
            preds[d][name] = [saved[x["id"]] for x in xs]
            print(f"{d:8} {name:17} {'done' if d in todo else 'cached'}", flush=True)
        del model
    if predict_only:  # e.g. the rules locally while PubMedBERT runs on a Kaggle GPU
        return {}
    result = {"negex": score_negex(data["negex"], preds["negex"]),
              "bioscope": score_bioscope(data["bioscope"], preds["bioscope"], audit)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scores.json").write_text(json.dumps(result, indent=1) + "\n")
    for d in ("negex", "bioscope"):
        key = "binary_macro_f1" if d == "negex" else "macro_f1_vs_silver"
        print(d, {m: round(v[key], 3) for m, v in result[d]["methods"].items()},
              "pubmedbert - context_extended:", result[d]["pubmedbert_minus_context_extended"])
    return result


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predict-only", help="comma-separated methods: cache predictions, no scoring "
                    "(PubMedBERT's can come from kaggle/kernel_ood instead)")
    args = ap.parse_args()
    main(args.predict_only.split(",") if args.predict_only else None)
