"""Paired comparison of two methods' saved predictions on one split.

    uv run python -m clinical_insights.context.compare --split dev --a context --b context_extended

Reads outputs/predictions/<split>_<method>.jsonl (run evaluate.py first) and
writes results/<split>/compare_<a>_vs_<b>.json.
"""
from __future__ import annotations

import argparse
import json

from clinical_insights.context.metrics import paired_bootstrap
from clinical_insights.paths import REPO_ROOT


def load(split: str, method: str) -> list[dict]:
    path = REPO_ROOT / "outputs" / "predictions" / f"{split}_{method}.jsonl"
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def main(split: str, a: str, b: str) -> dict:
    xa, xb = load(split, a), load(split, b)
    if [x["id"] for x in xa] != [x["id"] for x in xb]:
        raise SystemExit("prediction files cover different examples")
    r = paired_bootstrap(xa, [x["pred"] for x in xa], [x["pred"] for x in xb])
    result = {"split": split, "a": a, "b": b, "macro_f1_diff_b_minus_a": r["diff"],
              "diff_95ci": r["ci"], "share_resamples_b_not_better": r["share_b_not_better"]}
    out = REPO_ROOT / "results" / split / f"compare_{a}_vs_{b}.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{b} - {a} on {split}: {r['diff']:+.3f} macro-F1, 95% CI "
          f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}], b not better in "
          f"{100 * r['share_b_not_better']:.1f}% of resamples")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    args = ap.parse_args()
    main(args.split, args.a, args.b)
