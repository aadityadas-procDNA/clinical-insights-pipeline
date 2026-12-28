"""Export the fine-tuned classifier as a Hugging Face model folder, verify it, write its card.

    uv run python -m clinical_insights.context.export \\
        --src outputs/models/pubmedbert_full_seed0 --out outputs/hub/context-pubmedbert

1. Convert. A Kaggle checkpoint from before model.py (marker_classifier.pt, a
   pickled state dict) becomes the model.py layout: safetensors + config.
   A folder already in that layout is re-saved as is.
2. Verify. Reload with ContextClassifier (the same code the API will use),
   predict the dev split on this machine, and compare with the dev predictions
   the training run saved. Written to results/curve/<model>/export_check.json.
3. Write README.md, the model card. Every number in it is read from results/.

The test split is not read here; the card says so.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from clinical_insights.context import LABELS
from clinical_insights.context.metrics import report
from clinical_insights.context.model import (
    ContextClassifier,
    classifier_from_state,
    save_classifier,
)
from clinical_insights.paths import REPO_ROOT
from clinical_insights.serve.card import serving_section

RESULTS = REPO_ROOT / "results"
GITHUB = "https://github.com/aadityadas-procDNA/clinical-insights-pipeline"


def convert(src: Path, out: Path, run: dict, build: dict) -> None:
    extra = {"dev_macro_f1": run["dev"]["macro_f1"], "n_train": run["n_train"],
             "seed": run["seed"], "best_epoch": run["best_epoch"],
             "training": {"config": run["config"], "env": run["env"],
                          "code_commit": build.get("git_commit")}}
    tokenizer = AutoTokenizer.from_pretrained(src)
    if (src / "model.safetensors").exists():
        clf = ContextClassifier.load(src, device="cpu")
        model, base, max_length = clf.model, clf.config["base_model"], clf.max_length
    else:
        legacy = json.loads((src / "config.json").read_text(encoding="utf-8"))
        # weights_only: refuse anything in the pickle that is not a tensor.
        state = torch.load(src / "marker_classifier.pt", map_location="cpu", weights_only=True)
        base, max_length = legacy["base_model"], legacy["max_length"]
        model = classifier_from_state(base, len(tokenizer), state)
        assert abs(legacy["dev_macro_f1"] - run["dev"]["macro_f1"]) < 1e-12, "wrong run file"
    save_classifier(model, tokenizer, out, base_model=base, max_length=max_length, extra=extra)


EXAMPLES = [("The patient denied chest pain but reported palpitations.", "chest pain"),
            ("The patient denied chest pain but reported palpitations.", "palpitations"),
            ("Findings were suspicious for metastasis.", "metastasis")]


def run_examples(out: Path) -> list[dict]:
    clf = ContextClassifier.load(out)
    items = [{"sentence": s, "start": s.index(e), "end": s.index(e) + len(e)} for s, e in EXAMPLES]
    return [{**it, **p} for it, p in zip(items, clf.predict(items), strict=True)]


def verify(out: Path, curve_dir: Path, tag: str) -> dict:
    from clinical_insights.context.evaluate import load

    dev = load("dev")
    clf = ContextClassifier.load(out)
    pred = [p["label"] for p in clf.predict(dev, batch_size=32)]
    saved = {r["id"]: r["pred"] for r in map(
        json.loads, (curve_dir / "predictions" / f"{tag}.jsonl").open(encoding="utf-8"))}
    saved_pred = [saved[x["id"]] for x in dev]
    gold = [x["label"] for x in dev]
    differ = sum(a != b for a, b in zip(pred, saved_pred, strict=True))
    check = {"run": tag, "n": len(dev), "device": str(clf.device), "torch": torch.__version__,
             "agreement_with_training_run": 1 - differ / len(dev), "disagreements": differ,
             "macro_f1_exported": report(gold, pred)["macro_f1"],
             "macro_f1_training_run": report(gold, saved_pred)["macro_f1"]}
    (curve_dir / "export_check.json").write_text(json.dumps(check, indent=1) + "\n")
    return check


def _f(x: float) -> str:
    return f"{x:.3f}"


TEST_METHODS = (("majority", 'Always "present"'), ("context", "ConText rules (medspaCy defaults)"),
                ("context_extended", "ConText rules, extended from training-split errors"),
                ("pubmedbert", "**This model**"))


def test_section() -> tuple[str, str]:
    """(status note, results section) from results/test/, or a 'pending' note."""
    if not (RESULTS / "test" / "pubmedbert.json").exists():
        return ("> **Status: draft.** Every number below is on the **development** split. The "
                "held-out test split\n> has not been scored yet; it will be scored once, for "
                "all methods, and this card updated.", "")
    t = {m: json.loads((RESULTS / "test" / f"{m}.json").read_text()) for m, _ in TEST_METHODS}
    cmp_ = json.loads((RESULTS / "test" / "compare_context_extended_vs_pubmedbert.json")
                      .read_text())
    me = t["pubmedbert"]
    rows = "\n".join(f"| {name} | {_f(t[m]['macro_f1'])} | {_f(t[m]['macro_f1_95ci'][0])}–"
                     f"{_f(t[m]['macro_f1_95ci'][1])} | {_f(t[m]['per_label']['absent']['f1'])} | "
                     f"{_f(t[m]['per_label']['uncertain']['f1'])} |" for m, name in TEST_METHODS)
    lo, hi = cmp_["diff_95ci"]
    status = ("> **Status.** Scored once on the held-out **test** split, following an evaluation "
              "plan committed\n> before scoring. Research artefact; not for clinical decisions.")
    section = f"""## Results (test split, {me['n']:,} in-scope examples, 30 unseen documents)

Scored once, after training and all rule changes were frozen.

| Method | Test macro-F1 | 95% CI | Absent F1 | Uncertain F1 |
|---|---|---|---|---|
{rows}

**Primary comparison (pre-registered):** this model minus the extended rules, paired
document-level bootstrap: **+{_f(cmp_['macro_f1_diff_b_minus_a'])} macro-F1 (95% CI +{_f(lo)} to
+{_f(hi)})**. Accuracy {_f(me['accuracy'])}. Absent recall when no textbook negation word is near
the entity: {_f(me['subsets']['absent_without_standard_cue']['absent_recall'])} for this model,
{_f(t['context_extended']['subsets']['absent_without_standard_cue']['absent_recall'])} for the
extended rules (n = {me['subsets']['absent_without_standard_cue']['n']}).

"""
    return status, section


def model_card(run: dict, check: dict, examples: list[dict], repo_id: str) -> str:
    rules = {m: json.loads((RESULTS / "dev" / f"{m}.json").read_text())
             for m in ("majority", "context", "context_extended")}
    curve = json.loads((RESULTS / "dev" / "curve_pubmedbert.json").read_text())
    full = next(s for s in curve["by_size"] if s["n_train"] == run["n_train"])
    mine = next(r for r in curve["runs"]
                if r["n_train"] == run["n_train"] and r["seed"] == run["seed"])
    d = run["dev"]
    cfg = run["config"]
    lo, hi = mine["diff_95ci"]
    per_label = "\n".join(
        f"| {lab} | {_f(d['per_label'][lab]['precision'])} | {_f(d['per_label'][lab]['recall'])} "
        f"| {_f(d['per_label'][lab]['f1'])} | {d['per_label'][lab]['support']} |"
        for lab in LABELS)
    small = "\n".join(
        f"| {s['n_train']:,} | {_f(s['mean_macro_f1'])} | {_f(s['min'])}–{_f(s['max'])} "
        f"| {s['seeds_clearly_better']} / {s['seeds_clearly_worse']} |"
        for s in curve["by_size"])
    counts = run["train_label_counts"]
    status, test_results = test_section()
    serving = serving_section("teacher")
    present_share = d["per_label"]["present"]["support"] / d["n"]
    examples = "\n".join(
        f"| {e['sentence'][:e['start']]}[{e['sentence'][e['start']:e['end']]}]"
        f"{e['sentence'][e['end']:]} | {e['label']} | {e['scores'][e['label']]:.2f} |"
        for e in examples)
    return f"""---
license: cc-by-4.0
language:
- en
base_model: {run['model']}
pipeline_tag: text-classification
tags:
- clinical-nlp
- negation-detection
- assertion-status
- biomedical
- pytorch
- onnx
---

# Clinical context classifier (PubMedBERT, entity markers)

Given a sentence and the character span of a clinical entity in it, the model says whether the
text asserts the entity is **present**, **absent** (negated) or **uncertain** (hedged or possible).

Outputs of this model on three made-up sentences (entity in brackets):

| Sentence | Prediction | Probability |
|---|---|---|
{examples}

{status}

## Usage

The classifier is a small custom PyTorch module (encoder, then the hidden state at the `[E]`
marker, then a linear layer), so it loads through the project's package
(`clinical_insights.context.model`, about 100 lines of PyTorch) rather than
`transformers.AutoModel`. Code, experiments and evaluation:
[github.com/aadityadas-procDNA/clinical-insights-pipeline]({GITHUB}) (MIT).

```bash
pip install "clinical-insights-pipeline[model] @ git+{GITHUB}"
```

```python
from clinical_insights.context.model import ContextClassifier

# Downloads config.json, tokenizer.json and model.safetensors (no base-model weights).
clf = ContextClassifier.load("{repo_id}")
sentence = "No evidence of pneumothorax was seen."
start = sentence.index("pneumothorax")
clf.predict([{{"sentence": sentence, "start": start, "end": start + len("pneumothorax")}}])
# [{{'label': 'absent', 'scores': {{'present': ..., 'absent': ..., 'uncertain': ...}}}}]
```

Files: `model.safetensors` (weights), `config.json` (labels, `max_length`, the encoder's
architecture config), `tokenizer.json` (the PubMedBERT tokenizer plus the `[E]` `[/E]` tokens).

## Training

- **Base model:** [{run['model']}](https://huggingface.co/{run['model']}) (BERT-base, MIT licence).
- **Data:** MACCROBAT2020, 200 English clinical case reports annotated in brat format
  (figshare, [10.6084/m9.figshare.9764942.v2](https://doi.org/10.6084/m9.figshare.9764942.v2),
  CC BY 4.0). One example per annotated event. The label comes from its `POLARITY` attribute:
  `NEG` → absent; `UNCERTAIN`, `MAYBE_POS`, `MAYBE_NEG` → uncertain; none → present.
- **Split:** by document, so no report is in two splits. Entity types that are never
  negated or uncertain in the training split (Date, Duration, Lab_value, Outcome, Time) are out
  of scope.
- **Training set:** all {run['n_train']:,} in-scope training examples ({counts['present']:,}
  present, {counts['absent']:,} absent, {counts['uncertain']:,} uncertain).
- **Setup:** AdamW, learning rate {cfg['lr']}, batch size {cfg['batch_size']}, max length
  {cfg['max_length']} tokens (cropped around the entity), {run['epochs_planned']} epochs, kept the
  epoch with the best dev macro-F1 (epoch {run['best_epoch']}), seed {run['seed']}. One run on a
  {run['env']['device']}, {run['seconds']:.0f} s.

{test_results}## Results (dev split, {d['n']:,} in-scope examples)

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
{per_label}

**Macro-F1 {_f(d['macro_f1'])}**, accuracy {_f(d['accuracy'])}. Macro-F1 is the headline because
{present_share:.0%} of dev examples are present: always answering "present" already gets
{_f(rules['majority']['accuracy'])} accuracy but only {_f(rules['majority']['macro_f1'])} macro-F1.

| Method | Dev macro-F1 |
|---|---|
| Always "present" | {_f(rules['majority']['macro_f1'])} |
| ConText rules (medspaCy defaults) | {_f(rules['context']['macro_f1'])} |
| ConText rules, extended from training-split errors | {_f(rules['context_extended']['macro_f1'])} |
| **This model** (seed {run['seed']}) | **{_f(d['macro_f1'])}** |
| Same setup, mean of 3 seeds | {_f(full['mean_macro_f1'])} ({_f(full['min'])}–{_f(full['max'])}) |

Against the extended rules, the paired document-level bootstrap difference for this model is
+{_f(mine['diff_vs_context_extended'])} (95% CI +{_f(lo)} to +{_f(hi)}).

**How many labels does it need?** Learning curve, 3 random training subsets per size, dev
macro-F1; the last column counts seeds whose paired 95% CI against the extended rules lies
entirely above / below zero:

| Training examples | Mean macro-F1 | Range | Seeds clearly better / worse |
|---|---|---|---|
{small}

**Export check.** After conversion to safetensors this exact file was reloaded and run on the dev
split ({check['device']}, torch {check['torch']}). It agrees with the training run's own dev
predictions on {check['agreement_with_training_run']:.2%} of examples
({check['disagreements']} differ; training evaluated with fp16 on GPU): macro-F1
{_f(check['macro_f1_exported'])} vs {_f(check['macro_f1_training_run'])}.

{serving}## Limitations

- **Dev numbers are optimistic.** The epoch was chosen on dev, and the extended rules were written
  after reading dev errors too. The test split is the clean comparison.
- **One trained model.** Only seed 0's weights were kept; the 3 seeds ranged
  {_f(full['min'])}–{_f(full['max'])} on dev.
- **One corpus.** Case reports from the literature, not EHR notes; other note styles may differ.
- **Uncertain is the weak class.** It has only {counts['uncertain']} training examples and
  {d['per_label']['uncertain']['support']} dev examples, so its F1 is noisy.
- **Out-of-scope types.** Dates, durations, lab values, outcomes and times were excluded.
- The entity span must be given; this model does not find entities.

## Licence and attribution

Weights released under CC BY 4.0, the licence of the MACCROBAT training data (attribution:
MACCROBAT2020, DOI above). The base model, PubMedBERT, is MIT-licensed.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="pubmedbert", help="results/curve/<model>")
    ap.add_argument("--run", default="n8979_seed0", help="the run the weights came from")
    ap.add_argument("--repo-id", default="intrinsicvardhan/clinical-context-pubmedbert")
    ap.add_argument("--card-only", action="store_true",
                    help="only rewrite README.md in an existing export (uses export_check.json)")
    args = ap.parse_args()

    curve_dir = RESULTS / "curve" / args.model
    run = json.loads((curve_dir / f"{args.run}.json").read_text())
    build_path = curve_dir / "BUILD_INFO.json"
    build = json.loads(build_path.read_text()) if build_path.exists() else {}
    if args.card_only:
        check = json.loads((curve_dir / "export_check.json").read_text())
    else:
        convert(args.src, args.out, run, build)
        check = verify(args.out, curve_dir, args.run)
    print(json.dumps(check, indent=1))
    examples = run_examples(args.out)
    card = model_card(run, check, examples, args.repo_id)
    # newline="\n": the same bytes on Windows as on Linux
    (args.out / "README.md").write_text(card, encoding="utf-8", newline="\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
