"""Score a context-detection method on one split.

    uv run python -m clinical_insights.context.evaluate --method context --split dev

The test split is refused unless --final is given: during development every
choice is made on train/dev, and test is scored once, for all methods
together, at the end. Looking at test earlier would quietly tune on it.

Writes results/<split>/<method>.json (committed: every number in the README
comes from one of these files) and outputs/predictions/<split>_<method>.jsonl.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from collections.abc import Sequence

from clinical_insights.context import LABELS
from clinical_insights.context.metrics import bootstrap_macro_f1, report
from clinical_insights.context.rules import ConTextBaseline, ExtendedConText, MajorityBaseline
from clinical_insights.data.maccrobat import OUT as DATASET
from clinical_insights.paths import REPO_ROOT

HUB_MODEL = "intrinsicvardhan/clinical-context-pubmedbert"
HUB_REVISION = "2b1879d193b688d0ea8013bb6ea04de99a8cf789"  # the uploaded commit; never "main"


class PubMedBERTClassifier:
    """The fine-tuned model (full data, seed 0) exactly as published on the Hub."""

    def __init__(self, source: str = HUB_MODEL, revision: str | None = HUB_REVISION):
        from clinical_insights.context.model import ContextClassifier  # torch only when used
        self.clf = ContextClassifier.load(source, revision=revision)
        self.name = f"{source}@{revision[:7]}" if revision else str(source)

    def predict(self, examples: Sequence[dict]) -> list[str]:
        return [p["label"] for p in self.clf.predict(list(examples))]


METHODS = {
    "majority": MajorityBaseline,
    "pubmedbert": PubMedBERTClassifier,
    "context": lambda: ConTextBaseline(hypothetical_as="uncertain"),
    "context_hyp_present": lambda: ConTextBaseline(hypothetical_as="present"),
    "context_extended": ExtendedConText,
    "context_ext_triggers_only": lambda: ExtendedConText(type_rule=False),
    "context_ext_type_rule_only": lambda: ExtendedConText(triggers=False),
}

# For the "vocabulary" subset: does a textbook negation word sit within 6
# tokens of the entity? Fixed list, chosen before looking at results.
STANDARD_NEGATION = {"no", "not", "without", "denies", "denied", "negative", "neither", "nor",
                     "never"}
_TOKEN = re.compile(r"\w+|[^\w\s]")


def load(split: str, in_scope: bool = True) -> list[dict]:
    rows = [json.loads(line) for line in DATASET.open(encoding="utf-8")]
    return [x for x in rows if x["split"] == split and (x["in_scope"] or not in_scope)]


def annotate_subsets(examples: Sequence[dict]) -> None:
    """Add `mixed` (sentence holds entities with different gold labels) and
    `standard_cue` (textbook negation word within 6 tokens) to each example."""
    labels_in = collections.defaultdict(set)
    for x in examples:
        labels_in[(x["doc_id"], x["sentence"])].add(x["label"])
    for x in examples:
        x["mixed"] = len(labels_in[(x["doc_id"], x["sentence"])]) > 1
        s = x["sentence"].lower()
        near = _TOKEN.findall(s[:x["start"]])[-6:] + _TOKEN.findall(s[x["end"]:])[:6]
        x["standard_cue"] = bool(STANDARD_NEGATION & set(near))


def subset_scores(examples: Sequence[dict], pred: Sequence[str]) -> dict:
    out = {}
    for name, keep in (("mixed_sentence", lambda x: x["mixed"]),
                       ("single_label_sentence", lambda x: not x["mixed"])):
        idx = [i for i, x in enumerate(examples) if keep(x)]
        r = report([examples[i]["label"] for i in idx], [pred[i] for i in idx])
        out[name] = {"n": len(idx), "macro_f1": r["macro_f1"],
                     "absent_recall": r["per_label"]["absent"]["recall"],
                     "absent_support": r["per_label"]["absent"]["support"]}
    for name, has_cue in (("absent_with_standard_cue", True),
                          ("absent_without_standard_cue", False)):
        idx = [i for i, x in enumerate(examples)
               if x["label"] == "absent" and x["standard_cue"] == has_cue]
        hits = sum(pred[i] == "absent" for i in idx)
        out[name] = {"n": len(idx), "absent_recall": hits / len(idx) if idx else 0.0}
    return out


def confusion(gold: Sequence[str], pred: Sequence[str]) -> dict:
    c = collections.Counter(zip(gold, pred, strict=True))
    return {g: {p: c[(g, p)] for p in LABELS} for g in LABELS}


def main(method: str, split: str, final: bool) -> dict:
    if split == "test" and not final:
        raise SystemExit("test split is held out: pass --final only for the final comparison")
    examples = load(split)
    annotate_subsets(examples)
    model = METHODS[method]()
    pred = model.predict(examples)
    gold = [x["label"] for x in examples]
    lo, hi = bootstrap_macro_f1(examples, pred)
    result = {"method": method, "description": getattr(model, "name", method), "split": split,
              **report(gold, pred), "macro_f1_95ci": [lo, hi],
              "confusion_gold_by_pred": confusion(gold, pred),
              "subsets": subset_scores(examples, pred)}

    res_path = REPO_ROOT / "results" / split / f"{method}.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(result, indent=1) + "\n")
    pred_path = REPO_ROOT / "outputs" / "predictions" / f"{split}_{method}.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    with pred_path.open("w", encoding="utf-8") as f:
        for x, p in zip(examples, pred, strict=True):
            f.write(json.dumps({**x, "pred": p}, ensure_ascii=False) + "\n")

    print(f"{method} on {split} (n={result['n']}): macro-F1 {result['macro_f1']:.3f} "
          f"[95% CI {lo:.3f}-{hi:.3f}]  accuracy {result['accuracy']:.3f}")
    for lab, v in result["per_label"].items():
        print(f"  {lab:9} P {v['precision']:.3f}  R {v['recall']:.3f}  F1 {v['f1']:.3f}  "
              f"support {v['support']}")
    for name, v in result["subsets"].items():
        print(f"  {name:28} " + "  ".join(f"{k} {val:.3f}" if isinstance(val, float)
                                          else f"{k} {val}" for k, val in v.items()))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--method", choices=sorted(METHODS), required=True)
    ap.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    ap.add_argument("--final", action="store_true", help="allow scoring the test split")
    args = ap.parse_args()
    main(args.method, args.split, args.final)
