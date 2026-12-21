"""Score the distillation final test from the Kaggle predictions (docs/distillation_plan.md,
"Final test plan").

    uv run python -m clinical_insights.context.distill_final \
        --pred-dir outputs/kaggle_final_test --final

The comparisons, margin and verdict rule below were committed before any test
prediction existed. Every comparison is (model - teacher fp32):
  H1 (primary)  student fp32, MACCROBAT test, 3-label macro-F1, bootstrap by document
  H2            student int8, MACCROBAT test
  H3            student fp32, NegEx, binary macro-F1 (uncertain -> present), by sentence
  H4            student int8, NegEx

Writes results/distill/final/scores.json (aggregates only for NegEx, whose text and
predictions stay out of the repo) and copies the MACCROBAT test and dev predictions
(ids, labels, logits) to results/distill/final/predictions/.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Sequence
from pathlib import Path

from clinical_insights.context.metrics import bootstrap_macro_f1, paired_bootstrap, report
from clinical_insights.paths import REPO_ROOT

MARGIN = 0.03
MODELS = ("teacher_fp32", "teacher_int8", "student_fp32", "student_int8")
REFERENCE = "teacher_fp32"
COMPARISONS = {"H1": ("test", "student_fp32"), "H2": ("test", "student_int8"),
               "H3": ("negex", "student_fp32"), "H4": ("negex", "student_int8")}
BINARY = ("present", "absent")
OUT = REPO_ROOT / "results" / "distill" / "final"


def verdict(ci: Sequence[float], margin: float = MARGIN) -> str:
    """Non-inferiority verdict from the 95% interval of (model - reference)."""
    lo, hi = ci
    if lo > 0:
        return "non-inferior and better"
    if lo > -margin:
        return "non-inferior, but worse" if hi < 0 else "non-inferior"
    if hi < -margin:
        return "inferior"
    return "inconclusive"


def to_binary(pred: Sequence[str]) -> list[str]:
    return ["absent" if p == "absent" else "present" for p in pred]


def score(test: list[dict], negex: list[dict], preds: dict[str, dict[str, list[str]]],
          *, n_boot: int = 2000) -> dict:
    """preds[dataset][model] = labels in the order of that dataset's examples."""
    data = {"test": (test, None), "negex": (negex, BINARY)}
    result = {"margin": MARGIN, "reference": REFERENCE, "datasets": {}, "comparisons": {}}
    for name, (xs, labels) in data.items():
        gold = [x["label"] for x in xs]
        per_model = {}
        for model in MODELS:
            p = preds[name][model]
            p_eval = to_binary(p) if labels else p
            kw = {"labels": labels} if labels else {}
            r = report(gold, p_eval, **kw)
            lo, hi = bootstrap_macro_f1(xs, p_eval, n=n_boot, **kw)
            per_model[model] = {
                "macro_f1": r["macro_f1"], "macro_f1_95ci": [lo, hi],
                "accuracy": r["accuracy"], "per_label": r["per_label"],
                "same_label_as_reference": sum(a == b for a, b in
                                               zip(p, preds[name][REFERENCE], strict=True)),
                "share_predicted_uncertain": sum(q == "uncertain" for q in p) / len(p)}
        result["datasets"][name] = {
            "n": len(xs), "clusters": len({x["doc_id"] for x in xs}),
            "metric": "binary macro-F1" if labels else "3-label macro-F1",
            "labels": {lab: gold.count(lab) for lab in sorted(set(gold))}, "models": per_model}
    for h, (name, model) in COMPARISONS.items():
        xs, labels = data[name]
        ref, cand = preds[name][REFERENCE], preds[name][model]
        if labels:
            ref, cand = to_binary(ref), to_binary(cand)
        kw = {"labels": labels} if labels else {}
        r = paired_bootstrap(xs, ref, cand, n=n_boot, **kw)
        result["comparisons"][h] = {
            "dataset": name, "model": model, "minus": REFERENCE, "diff": r["diff"],
            "diff_95ci": r["ci"], "verdict": verdict(r["ci"]),
            "primary": h == "H1"}
    return result


def _read(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def _aligned(path: Path, xs: list[dict]) -> list[str]:
    rows = _read(path)
    if set(rows) != {x["id"] for x in xs}:
        raise SystemExit(f"{path.name} covers different examples than the dataset")
    return [rows[x["id"]]["pred"] for x in xs]


def main(pred_dir: Path, final: bool) -> dict:
    if not final:
        raise SystemExit("this scores the test split: pass --final only for the final test")
    from clinical_insights.context.evaluate import load
    from clinical_insights.context.evaluate_ood import load as load_ood

    test, negex = load("test"), load_ood("negex")
    pdir = pred_dir / "predictions"
    preds = {name: {m: _aligned(pdir / f"{name}_{m}.jsonl", xs) for m in MODELS}
             for name, xs in (("test", test), ("negex", negex))}
    result = score(test, negex, preds)

    # Descriptive: the fresh CPU teacher against its published predictions.
    published = {"test": REPO_ROOT / "outputs" / "predictions" / "test_pubmedbert.jsonl",
                 "negex": REPO_ROOT / "outputs" / "predictions" / "ood_negex_pubmedbert.jsonl"}
    result["teacher_vs_published"] = {}
    for name, xs in (("test", test), ("negex", negex)):
        if published[name].exists():
            old = _aligned(published[name], xs)
            result["teacher_vs_published"][name] = {
                "labels_changed": sum(a != b for a, b in
                                      zip(old, preds[name][REFERENCE], strict=True)),
                "n": len(xs)}
    result["kaggle"] = {f: json.loads((pred_dir / f).read_text())
                        for f in ("checks.json", "env.json", "BUILD_INFO.json",
                                  "BUILD_INFO_E.json") if (pred_dir / f).exists()}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scores.json").write_text(json.dumps(result, indent=1) + "\n")
    (OUT / "predictions").mkdir(exist_ok=True)
    for f in sorted(pdir.glob("test_*.jsonl")) + sorted(pdir.glob("dev_*.jsonl")):
        shutil.copy(f, OUT / "predictions" / f.name)

    for name, d in result["datasets"].items():
        print(f"{name} (n={d['n']}, {d['metric']}):")
        for m, v in d["models"].items():
            lo, hi = v["macro_f1_95ci"]
            print(f"  {m:13} {v['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}]  "
                  f"same label as teacher {v['same_label_as_reference']}/{d['n']}")
    for h, c in result["comparisons"].items():
        lo, hi = c["diff_95ci"]
        print(f"{h} {c['model']} - {c['minus']} on {c['dataset']}: {c['diff']:+.3f} "
              f"[{lo:+.3f}, {hi:+.3f}] -> {c['verdict']}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred-dir", type=Path, required=True,
                    help="downloaded Kaggle output (holds predictions/ and checks.json)")
    ap.add_argument("--final", action="store_true", help="allow scoring the test split")
    args = ap.parse_args()
    main(args.pred_dir, args.final)
