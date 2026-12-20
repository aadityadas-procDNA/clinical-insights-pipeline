"""Error analysis of the fine-tuned model. Read-only: nothing here changes a method.

    uv run python -m clinical_insights.context.errors           # dev + test
    uv run python -m clinical_insights.context.errors --dump    # print errors for reading

The test split was scored once (README, "Final test results"). Analysing its
errors describes the final model; it must not feed back into any method.

1. Score dev and test with the published model, keeping class probabilities
   (cached in outputs/predictions/<split>_pubmedbert_scores.jsonl).
2. Join extended-ConText predictions (outputs/predictions/<split>_context_extended.jsonl
   from evaluate.py), so each error is either shared with the rules or the model's own.
3. Join the hand-assigned error categories (results/error_analysis/categories.csv).
4. Write results/error_analysis/pubmedbert.json: confusion, error rates by entity
   type and subset, confidence of right and wrong predictions, agreement with the
   rules, and the category counts.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from collections.abc import Sequence

from clinical_insights.context import LABELS
from clinical_insights.context.evaluate import (
    HUB_MODEL,
    HUB_REVISION,
    annotate_subsets,
    confusion,
    load,
)
from clinical_insights.paths import REPO_ROOT

SPLITS = ("dev", "test")
PRED_DIR = REPO_ROOT / "outputs" / "predictions"
OUT_DIR = REPO_ROOT / "results" / "error_analysis"
CATEGORIES = OUT_DIR / "categories.csv"
RULES = "context_extended"


def scored(split: str) -> list[dict]:
    """In-scope examples of a split with model probabilities and rule predictions."""
    cache = PRED_DIR / f"{split}_pubmedbert_scores.jsonl"
    examples = load(split)
    annotate_subsets(examples)
    if cache.exists():
        probs = {r["id"]: r["scores"] for r in map(json.loads, cache.open(encoding="utf-8"))}
    else:
        from clinical_insights.context.model import ContextClassifier
        clf = ContextClassifier.load(HUB_MODEL, revision=HUB_REVISION)
        out = clf.predict(examples)
        probs = {x["id"]: p["scores"] for x, p in zip(examples, out, strict=True)}
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("w", encoding="utf-8") as f:
            for i, s in probs.items():
                f.write(json.dumps({"id": i, "scores": s}) + "\n")
    rules = {r["id"]: r["pred"] for r in map(
        json.loads, (PRED_DIR / f"{split}_{RULES}.jsonl").open(encoding="utf-8"))}
    for x in examples:
        x["scores"] = probs[x["id"]]
        x["pred"] = max(LABELS, key=lambda lab: x["scores"][lab])
        x["confidence"] = x["scores"][x["pred"]]
        x["rules_pred"] = rules[x["id"]]
        x["n_tokens"] = len(x["sentence"].split())
    return examples


def marked(x: dict) -> str:
    s = x["sentence"]
    return f"{s[:x['start']]}[[{s[x['start']:x['end']]}]]{s[x['end']:]}"


def load_categories() -> dict[str, dict]:
    if not CATEGORIES.exists():
        return {}
    with CATEGORIES.open(encoding="utf-8", newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def _rate(rows: Sequence[dict]) -> dict:
    wrong = sum(x["pred"] != x["label"] for x in rows)
    return {"n": len(rows), "errors": wrong, "error_rate": wrong / len(rows) if rows else 0.0}


def summarise(split: str, examples: list[dict], cats: dict[str, dict]) -> dict:
    gold = [x["label"] for x in examples]
    pred = [x["pred"] for x in examples]
    errs = [x for x in examples if x["pred"] != x["label"]]
    by_type = collections.defaultdict(list)
    for x in examples:
        by_type[x["entity_type"]].append(x)
    agree = collections.Counter(
        ("model right" if x["pred"] == x["label"] else "model wrong",
         "rules right" if x["rules_pred"] == x["label"] else "rules wrong") for x in examples)
    bins = [0.0, 0.5, 0.7, 0.9, 0.99, 1.0001]
    reliability = []
    for lo, hi in zip(bins, bins[1:], strict=False):
        rows = [x for x in examples if lo <= x["confidence"] < hi]
        reliability.append({"bin": f"{lo:.2f}-{min(hi, 1):.2f}", "n": len(rows),
                            "accuracy": sum(x["pred"] == x["label"] for x in rows) / len(rows)
                            if rows else None})
    missing = [x["id"] for x in errs if x["id"] not in cats]
    return {
        "split": split, "n": len(examples), "errors": len(errs),
        "confusion_gold_by_pred": confusion(gold, pred),
        "by_entity_type": {t: _rate(rows) for t, rows in
                           sorted(by_type.items(), key=lambda kv: -len(kv[1]))},
        "by_subset": {"mixed_sentence": _rate([x for x in examples if x["mixed"]]),
                      "single_label_sentence": _rate([x for x in examples if not x["mixed"]]),
                      "standard_cue_nearby": _rate([x for x in examples if x["standard_cue"]]),
                      "no_standard_cue_nearby": _rate([x for x in examples
                                                       if not x["standard_cue"]])},
        "agreement_with_rules": {f"{a}, {b}": n for (a, b), n in sorted(agree.items())},
        "confidence": {"median_when_right": _median([x["confidence"] for x in examples
                                                     if x["pred"] == x["label"]]),
                       "median_when_wrong": _median([x["confidence"] for x in errs]),
                       "reliability": reliability},
        "categories": dict(collections.Counter(cats[x["id"]]["category"] for x in errs
                                               if x["id"] in cats).most_common()),
        "uncategorised_errors": missing,
    }


def _median(v: list[float]) -> float | None:
    v = sorted(v)
    if not v:
        return None
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2


def main(dump: bool) -> dict:
    cats = load_categories()
    out = {"model": f"{HUB_MODEL}@{HUB_REVISION[:7]}", "rules": RULES, "splits": {}}
    for split in SPLITS:
        examples = scored(split)
        if dump:
            for x in sorted((x for x in examples if x["pred"] != x["label"]),
                            key=lambda x: (x["label"], x["pred"])):
                print(f"{split}\t{x['id']}\t{x['entity_type']}\tgold={x['label']}\t"
                      f"pred={x['pred']}({x['confidence']:.2f})\trules={x['rules_pred']}\t"
                      f"{marked(x)}")
            continue
        out["splits"][split] = summarise(split, examples, cats)
    if not dump:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "pubmedbert.json").write_text(json.dumps(out, indent=1) + "\n")
        for split, s in out["splits"].items():
            print(f"{split}: {s['errors']} errors of {s['n']}; categories {s['categories']}; "
                  f"uncategorised {len(s['uncategorised_errors'])}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dump", action="store_true", help="print every error for reading")
    main(ap.parse_args().dump)
