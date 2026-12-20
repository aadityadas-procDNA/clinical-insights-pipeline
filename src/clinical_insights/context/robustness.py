"""Boundary-shift robustness: what happens when the entity span is wrong?

    uv run python -m clinical_insights.context.robustness --split test

In the pipeline an NER model supplies the spans, and NER spans rarely match the
gold annotation exactly: they gain or lose neighbouring words. This re-runs the
frozen methods with systematically perturbed spans. Nothing is tuned; like the
error analysis it only describes the final methods, so running it on the
(already scored) test split is allowed.

Perturbations (a word is a \\w+ token; punctuation is skipped, never absorbed
at an edge):
  gold                  the annotated span
  left+1 / left+2       extend the start by 1 / 2 words (can swallow a cue: "[no chest pain]")
  right+1 / right+2     extend the end by 1 / 2 words
  both+1                extend both sides by 1 word
  trim_first/trim_last  drop the first / last word of a multi-word span
Where a perturbation cannot apply (sentence edge, single-word span) the gold span
is kept and the example counts as "not applied".

Writes results/robustness/<split>.json.
"""
from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence

from clinical_insights.context.evaluate import (
    METHODS,
    STANDARD_NEGATION,
    annotate_subsets,
    load,
)
from clinical_insights.context.metrics import bootstrap_macro_f1, report
from clinical_insights.paths import REPO_ROOT

PERTURBATIONS = ("gold", "left+1", "left+2", "right+1", "right+2", "both+1",
                 "trim_first", "trim_last")
EVAL_METHODS = ("context_extended", "pubmedbert")
_WORD = re.compile(r"\w+")


def perturb(sentence: str, start: int, end: int, kind: str) -> tuple[int, int, bool]:
    """New (start, end) for one perturbation, and whether it changed the span."""
    words = [(m.start(), m.end()) for m in _WORD.finditer(sentence)]
    inside = [k for k, (s, e) in enumerate(words) if s < end and e > start]
    if kind == "gold" or not inside:
        return start, end, False
    i, j = inside[0], inside[-1]
    new_s, new_e = start, end
    if kind.startswith(("left", "both")):
        k = 1 if kind == "both+1" else int(kind[-1])
        new_s = words[max(0, i - k)][0] if i > 0 else start
    if kind.startswith(("right", "both")):
        k = 1 if kind == "both+1" else int(kind[-1])
        new_e = words[min(len(words) - 1, j + k)][1] if j < len(words) - 1 else end
    if kind == "trim_first" and j > i:
        new_s = words[i + 1][0]
    if kind == "trim_last" and j > i:
        new_e = words[j - 1][1]
    if kind not in PERTURBATIONS:
        raise ValueError(f"unknown perturbation {kind!r}")
    return new_s, new_e, (new_s, new_e) != (start, end)


def perturbed(examples: Sequence[dict], kind: str) -> tuple[list[dict], list[bool], list[bool]]:
    """Copies of the examples with the perturbed span; flags: applied, swallowed a cue."""
    out, applied, cue = [], [], []
    for x in examples:
        s, e, ok = perturb(x["sentence"], x["start"], x["end"], kind)
        added = x["sentence"][s:x["start"]].lower() + " " + x["sentence"][x["end"]:e].lower()
        out.append({**x, "start": s, "end": e, "entity": x["sentence"][s:e]})
        applied.append(ok)
        cue.append(ok and bool(STANDARD_NEGATION & set(_WORD.findall(added))))
    return out, applied, cue


def _subset_report(gold, pred, keep):
    idx = [i for i, k in enumerate(keep) if k]
    if not idx:
        return None
    r = report([gold[i] for i in idx], [pred[i] for i in idx])
    return {"n": len(idx), "macro_f1": r["macro_f1"],
            "absent_recall": r["per_label"]["absent"]["recall"],
            "absent_support": r["per_label"]["absent"]["support"]}


def main(split: str, methods: Sequence[str] = EVAL_METHODS) -> dict:
    examples = load(split)
    annotate_subsets(examples)
    gold = [x["label"] for x in examples]
    out = {"split": split, "n": len(examples), "perturbations": list(PERTURBATIONS),
           "methods": {}}
    for name in methods:
        model = METHODS[name]()
        base = None
        res = {}
        for kind in PERTURBATIONS:
            xs, applied, cue = perturbed(examples, kind)
            pred = model.predict(xs)
            if kind == "gold":
                base = pred
            r = report(gold, pred)
            lo, hi = bootstrap_macro_f1(examples, pred)
            flips = [p != b for p, b in zip(pred, base, strict=True)]
            n_app = sum(applied)
            res[kind] = {
                "macro_f1": r["macro_f1"], "macro_f1_95ci": [lo, hi],
                "per_label_f1": {lab: v["f1"] for lab, v in r["per_label"].items()},
                "n_applied": n_app,
                "flip_rate_when_applied": (sum(f for f, a in zip(flips, applied, strict=True)
                                               if a) / n_app) if n_app else 0.0,
                "applied_subset": {"gold_span": _subset_report(gold, base, applied),
                                   "perturbed": _subset_report(gold, pred, applied)},
                "swallowed_negation_cue": {"gold_span": _subset_report(gold, base, cue),
                                           "perturbed": _subset_report(gold, pred, cue)},
            }
            print(f"{split} {name:17} {kind:10} macro-F1 {r['macro_f1']:.3f} "
                  f"applied {n_app:5d}  flips {res[kind]['flip_rate_when_applied']:.3f}",
                  flush=True)
        out["methods"][name] = res
    path = REPO_ROOT / "results" / "robustness" / f"{split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--methods", default=",".join(EVAL_METHODS))
    args = ap.parse_args()
    main(args.split, args.methods.split(","))
