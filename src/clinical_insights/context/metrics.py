"""Classification metrics for context detection.

Macro-F1 is the headline: F1 per label, averaged with equal weight, so the
rare labels (absent ~7%, uncertain ~1.5%) count as much as "present". Accuracy
is reported only to show how misleading it is here.

Confidence intervals use a document-level (cluster) bootstrap: examples from
the same case report share a writer and a style, so they are not independent.
Resampling single examples would pretend we have more independent evidence
than we do and give intervals that are too narrow.
"""
from __future__ import annotations

import random
from collections.abc import Sequence

from clinical_insights.context import LABELS


def report(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str] = LABELS) -> dict:
    if len(gold) != len(pred):
        raise ValueError(f"{len(gold)} gold labels but {len(pred)} predictions")
    per_label = {}
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred, strict=True))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred, strict=True))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0.0  # never predicted -> 0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[lab] = {"precision": precision, "recall": recall, "f1": f1,
                          "support": tp + fn}
    return {
        "n": len(gold),
        "accuracy": sum(g == p for g, p in zip(gold, pred, strict=True)) / len(gold),
        "macro_f1": sum(v["f1"] for v in per_label.values()) / len(labels),
        "per_label": per_label,
    }


def bootstrap_macro_f1(examples: Sequence[dict], pred: Sequence[str],
                       n: int = 2000, seed: int = 0, alpha: float = 0.05,
                       labels: Sequence[str] = LABELS) -> tuple[float, float]:
    """Percentile CI for macro-F1, resampling whole documents with replacement."""
    by_doc: dict[str, list[int]] = {}
    for i, x in enumerate(examples):
        by_doc.setdefault(x["doc_id"], []).append(i)
    docs = sorted(by_doc)
    rng = random.Random(seed)
    scores = []
    for _ in range(n):
        idx = [i for d in rng.choices(docs, k=len(docs)) for i in by_doc[d]]
        gold = [examples[i]["label"] for i in idx]
        scores.append(report(gold, [pred[i] for i in idx], labels)["macro_f1"])
    scores.sort()
    return scores[int(n * alpha / 2)], scores[min(n - 1, int(n * (1 - alpha / 2)))]


def paired_bootstrap(examples: Sequence[dict], pred_a: Sequence[str], pred_b: Sequence[str],
                     n: int = 2000, seed: int = 0, alpha: float = 0.05,
                     labels: Sequence[str] = LABELS) -> dict:
    """Macro-F1 difference (b - a) with a CI from the SAME document resamples.

    Pairing matters: both methods face the same hard and easy documents in each
    resample, so the noise they share cancels. Two separate CIs that overlap can
    still hide a clear, consistent difference.
    """
    by_doc: dict[str, list[int]] = {}
    for i, x in enumerate(examples):
        by_doc.setdefault(x["doc_id"], []).append(i)
    docs = sorted(by_doc)
    rng = random.Random(seed)
    gold_all = [x["label"] for x in examples]
    diffs = []
    for _ in range(n):
        idx = [i for d in rng.choices(docs, k=len(docs)) for i in by_doc[d]]
        gold = [gold_all[i] for i in idx]
        diffs.append(report(gold, [pred_b[i] for i in idx], labels)["macro_f1"]
                     - report(gold, [pred_a[i] for i in idx], labels)["macro_f1"])
    diffs.sort()
    return {"diff": report(gold_all, pred_b, labels)["macro_f1"]
            - report(gold_all, pred_a, labels)["macro_f1"],
            "ci": [diffs[int(n * alpha / 2)], diffs[min(n - 1, int(n * (1 - alpha / 2)))]],
            "share_b_not_better": sum(d <= 0 for d in diffs) / n}
