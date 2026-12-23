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

Descriptive follow-up, from the committed predictions (no Kaggle output needed):

    uv run python -m clinical_insights.context.distill_final --describe --final

writes results/distill/final/disagreements.json: where teacher and student fp32 differ on
test, who matches gold, by gold label and by the hand-assigned pattern in
disagreement_patterns.csv (my reading of each sentence, not a measurement).

Writes results/distill/final/scores.json (aggregates only for NegEx, whose text and
predictions stay out of the repo) and copies the MACCROBAT test and dev predictions
(ids, labels, logits) to results/distill/final/predictions/.
"""
from __future__ import annotations

import argparse
import collections
import csv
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


def disagreements(xs: list[dict], teacher: Sequence[str], student: Sequence[str],
                  patterns: dict[str, str] | None = None) -> dict:
    """Examples where the two models differ, and which one matches gold."""
    rows: list[dict] = []
    by_gold = collections.defaultdict(collections.Counter)
    by_pattern = collections.defaultdict(collections.Counter)
    for x, t, s in zip(xs, teacher, student, strict=True):
        if t == s:
            continue
        who = "teacher" if t == x["label"] else "student" if s == x["label"] else "neither"
        pat = (patterns or {}).get(x["id"])
        rows.append({"id": x["id"], "doc_id": x["doc_id"], "gold": x["label"],
                     "teacher": t, "student": s, "right": who, "pattern": pat})
        by_gold[x["label"]][who] += 1
        if patterns is not None:
            by_pattern[pat or "unlabelled"][who] += 1
    pred_unc = {m: sum(p == "uncertain" for p in ps)
                for m, ps in (("teacher", teacher), ("student", student))}
    hit_unc = {m: sum(p == x["label"] == "uncertain" for x, p in zip(xs, ps, strict=True))
               for m, ps in (("teacher", teacher), ("student", student))}
    out = {"n": len(xs), "n_disagree": len(rows),
           "right": dict(collections.Counter(r["right"] for r in rows)),
           "by_gold": {k: dict(v) for k, v in sorted(by_gold.items())},
           "uncertain": {"gold": sum(x["label"] == "uncertain" for x in xs),
                         "predicted": pred_unc, "predicted_and_gold": hit_unc},
           "docs_of_uncertain_misses_by_student": dict(collections.Counter(
               r["doc_id"] for r in rows if r["gold"] == "uncertain" and r["right"] == "teacher"))}
    if patterns is not None:
        out["by_pattern"] = {k: dict(v) for k, v in sorted(by_pattern.items())}
    out["examples"] = rows
    return out


def describe() -> dict:
    """Disagreements on test (and dev, for comparison) from the committed predictions."""
    from clinical_insights.context.evaluate import load

    pdir = OUT / "predictions"
    pat_file = OUT / "disagreement_patterns.csv"
    with pat_file.open(encoding="utf-8", newline="") as f:
        patterns = {r["id"]: r["pattern"] for r in csv.DictReader(f)}
    result = {}
    for split in ("test", "dev"):
        xs = load(split)
        t = _aligned(pdir / f"{split}_teacher_fp32.jsonl", xs)
        s = _aligned(pdir / f"{split}_student_fp32.jsonl", xs)
        result[split] = disagreements(xs, t, s, patterns if split == "test" else None)
    (OUT / "disagreements.json").write_text(json.dumps(result, indent=1) + "\n")
    for split, d in result.items():
        print(f"{split}: {d['n_disagree']} of {d['n']} differ; right {d['right']}; "
              f"uncertain predicted {d['uncertain']['predicted']}, "
              f"correct {d['uncertain']['predicted_and_gold']} of {d['uncertain']['gold']}")
        for k, v in d.get("by_pattern", {}).items():
            print(f"  {k:26} {v}")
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
    ap.add_argument("--pred-dir", type=Path,
                    help="downloaded Kaggle output (holds predictions/ and checks.json)")
    ap.add_argument("--final", action="store_true", help="allow scoring the test split")
    ap.add_argument("--describe", action="store_true",
                    help="disagreements from the committed predictions (after the final test)")
    args = ap.parse_args()
    if args.describe:
        if not args.final:
            raise SystemExit("this reads the test split: pass --final as well")
        describe()
    else:
        if args.pred_dir is None:
            ap.error("--pred-dir is required unless --describe")
        main(args.pred_dir, args.final)
