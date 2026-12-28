"""Export the distilled student (experiment E) as a Hugging Face model folder, verify it,
write its card.

    uv run python -m clinical_insights.context.export_student \\
        --src outputs/kaggle_final/distill/E/pubmedbert6l_final/model/insample_seed0 \\
        --out outputs/hub/context-pubmedbert-6l

1. Copy. The Kaggle run already saved the model.py layout (safetensors + config +
   tokenizer), so the files are copied unchanged.
2. Verify. Reload the copy with ContextClassifier on this machine's CPU, predict the dev
   split and compare with experiment E's saved fp32 dev predictions. Written to
   results/distill/E/export_check.json.
3. Write README.md, the model card. Every number in it is read from results/.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open

from clinical_insights.context import LABELS
from clinical_insights.context.model import ContextClassifier
from clinical_insights.paths import REPO_ROOT
from clinical_insights.serve.card import serving_section

D = REPO_ROOT / "results" / "distill"
GITHUB = "https://github.com/aadityadas-procDNA/clinical-insights-pipeline"
TEACHER = "intrinsicvardhan/clinical-context-pubmedbert"
FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")


def _j(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def n_params(folder: Path) -> int:
    with safe_open(folder / "model.safetensors", framework="pt") as f:
        return sum(_prod(f.get_slice(k).get_shape()) for k in f.keys())


def _prod(shape) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def verify(out: Path) -> dict:
    from clinical_insights.context.evaluate import load

    dev = load("dev")
    clf = ContextClassifier.load(out, device="cpu")
    pred = [p["label"] for p in clf.predict(dev, batch_size=8)]
    ref_path = D / "E" / "int8_student_fp32_dev_predictions.jsonl"
    with ref_path.open(encoding="utf-8") as f:
        ref = {r["id"]: r["pred"] for r in map(json.loads, f)}
    differ = sum(p != ref[x["id"]] for x, p in zip(dev, pred, strict=True))
    check = {"n": len(dev), "device": "cpu", "torch": torch.__version__,
             "compared_with": str(ref_path.relative_to(REPO_ROOT)).replace("\\", "/"),
             "labels_changed": differ}
    (D / "E" / "export_check.json").write_text(json.dumps(check, indent=1) + "\n")
    return check


def _f(x: float) -> str:
    return f"{x:.3f}"


def model_card(out: Path, check: dict, repo_id: str) -> str:
    run = _j(D / "E" / "pubmedbert6l_final" / "insample_seed0.json")
    final = _j(D / "final" / "scores.json")
    dis = _j(D / "final" / "disagreements.json")
    speed_file = _j(D / "E" / "speed.json")
    speed = {(r["arch"], r["precision"]): r for r in speed_file["rows"]}
    cpu = speed_file["environment"]["cpu"]
    int8 = _j(D / "E" / "int8_student.json")
    test = final["datasets"]["test"]
    negex = final["datasets"]["negex"]
    comp = final["comparisons"]
    params = n_params(out)
    serving = serving_section("student", speed_note=(
        "This is a different CPU from the Speed section above: there batch 32 was faster per "
        "entity, here batch 1 was."))

    def row(name, m):
        t, n = test["models"][m], negex["models"][m]
        lo, hi = t["macro_f1_95ci"]
        return (f"| {name} | {_f(t['macro_f1'])} ({_f(lo)}–{_f(hi)}) | "
                f"{_f(t['per_label']['absent']['f1'])} | {_f(t['per_label']['uncertain']['f1'])} | "
                f"{_f(n['macro_f1'])} |")

    def cmp_row(h, what):
        c = comp[h]
        lo, hi = c["diff_95ci"]
        return f"| {h} | {what} | {c['diff']:+.3f} ({lo:+.3f} to {hi:+.3f}) | {c['verdict']} |"

    unc = {s: dis[s]["uncertain"] for s in ("dev", "test")}
    unc_rows = "\n".join(
        f"| {s} | {u['gold']} | {u['predicted']['teacher']} / {u['predicted']['student']} | "
        f"{u['predicted_and_gold']['teacher']} / {u['predicted_and_gold']['student']} |"
        for s, u in unc.items())

    def ms(arch, batch):
        return " / ".join(f"{speed[(arch, p)][batch]['ms_per_entity']:.0f}"
                          for p in ("fp32", "int8"))

    speed_rows = "\n".join(
        f"| batch {b[5:]}, fp32 / int8 | {ms('teacher', b)} | {ms('pubmedbert6l', b)} |"
        for b in ("batch1", "batch32"))
    d = run["dev"]
    per_label = "\n".join(
        f"| {lab} | {_f(d['per_label'][lab]['precision'])} | {_f(d['per_label'][lab]['recall'])} "
        f"| {_f(d['per_label'][lab]['f1'])} | {d['per_label'][lab]['support']} |" for lab in LABELS)
    return f"""---
license: cc-by-4.0
language:
- en
base_model: {run['student']}
pipeline_tag: text-classification
tags:
- clinical-nlp
- negation-detection
- assertion-status
- biomedical
- knowledge-distillation
- pytorch
- onnx
---

# Clinical context classifier, distilled (PubMedBERT, 6 layers)

Given a sentence and the character span of a clinical entity in it, the model says whether the
text asserts the entity is **present**, **absent** (negated) or **uncertain** (hedged or possible).
It is a half-depth student distilled from
[`{TEACHER}`](https://huggingface.co/{TEACHER}) (the *teacher*, 12 layers): about twice as fast on
a CPU, with {params / 1e6:.1f}M parameters.

> **Status: research artefact, not for clinical decisions.** On the held-out test split a
> pre-registered non-inferiority test against the teacher was **inconclusive**
> ({comp['H1']['diff']:+.3f} macro-F1, 95% CI {comp['H1']['diff_95ci'][0]:+.3f} to
> {comp['H1']['diff_95ci'][1]:+.3f}; margin {final['margin']}). Prefer the teacher unless CPU speed
> matters more than finding every hedged mention.

## Usage

The classifier is a small custom PyTorch module (encoder, then the hidden state at the `[E]`
marker, then a linear layer), loaded through the project's package rather than
`transformers.AutoModel`. Code, experiments and evaluation: [the GitHub repo]({GITHUB}) (MIT).

```bash
pip install "clinical-insights-pipeline[model] @ git+{GITHUB}"
```

```python
from clinical_insights.context.model import ContextClassifier

clf = ContextClassifier.load("{repo_id}")
sentence = "No evidence of pneumothorax was seen."
start = sentence.index("pneumothorax")
clf.predict([{{"sentence": sentence, "start": start, "end": start + len("pneumothorax")}}])
# [{{'label': ..., 'scores': {{'present': ..., 'absent': ..., 'uncertain': ...}}}}]
```

Files: `model.safetensors` (weights), `config.json` (labels, `max_length`, the encoder's
architecture config, the distillation settings), `tokenizer.json` (PubMedBERT's tokenizer plus the
`[E]` `[/E]` tokens).

## How it was made

- **Student:** [{run['student']}](https://huggingface.co/{run['student']}) with only encoder layers
  {', '.join(map(str, run['keep_layers']))} kept (6 of 12), then trained.
- **Loss:**
  `α · T² · KL(softmax(teacher / T) ‖ softmax(student / T)) + (1 − α) · cross-entropy(gold)`,
  with T = {run['temperature']}, α = {run['alpha']}. The teacher's outputs are its in-sample
  logits on the training split.
- **Data:** MACCROBAT2020 (CC BY 4.0), the teacher's {run['n_train']:,} in-scope training examples,
  split by document.
- **Setup:** AdamW, learning rate {run['lr']}, batch size {run['batch_size']}, max length
  {run['max_length']}, {run['epochs']} epochs, kept the best dev epoch ({run['kept_epoch']}),
  seed {run['seed']}, one run on a {run['env']['device']}.
- **How the setting was chosen:** on dev, comparing gold-only training, in-sample and out-of-fold
  teacher signals, T ∈ {{1, 2, 4}} × α ∈ {{0.5, 0.9}} with 3 seeds each, and two smaller students
  that did not reach the bar. The full record is in `docs/distillation_plan.md` in the repo.

## Results (test split, {test['n']:,} in-scope examples, 30 unseen documents)

Scored once, by a plan committed before any test prediction existed, on a CPU.

| Model | Test macro-F1 (95% CI) | Absent F1 | Uncertain F1 | NegEx binary macro-F1 |
|---|---|---|---|---|
{row('Teacher (12 layers)', 'teacher_fp32')}
{row('**This model**', 'student_fp32')}
{row('This model, dynamic int8', 'student_int8')}

Pre-registered comparisons (model minus teacher, paired bootstrap by document for MACCROBAT and
by sentence for NegEx; non-inferior means the lower bound is above −{final['margin']}):

| | Comparison | Difference (95% CI) | Verdict |
|---|---|---|---|
{cmp_row('H1', 'this model, MACCROBAT test (primary)')}
{cmp_row('H2', 'int8, MACCROBAT test')}
{cmp_row('H3', 'this model, NegEx (binary)')}
{cmp_row('H4', 'int8, NegEx (binary)')}

**Where it differs from the teacher.** On test the two disagree on {dis['test']['n_disagree']}
examples, and each matches gold on {dis['test']['right']['teacher']} of them. The systematic
difference is that this model predicts *uncertain* less often:

| Split | Gold uncertain | Predicted uncertain (teacher / this) | Correct (teacher / this) |
|---|---|---|---|
{unc_rows}

On dev that only removed false alarms; on test it also missed real hedges, most of them in one
differential-diagnosis sentence. With fewer than 30 uncertain examples per split, the sign of the
difference can turn on a handful of sentences.

## Results (dev split, {d['n']:,} examples)

Macro-F1 **{_f(d['macro_f1'])}**, accuracy {_f(d['accuracy'])}. This is optimistic: the setting and
the epoch were chosen on dev, and the test result above is lower.

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
{per_label}

## Speed (CPU)

Milliseconds per entity on a Kaggle {cpu} with 4 threads
(`results/distill/E/speed.json`):

| | Teacher | This model |
|---|---|---|
{speed_rows}

Dynamic int8 (`torch.ao.quantization.quantize_dynamic` on the linear layers) shrinks the weights
from {int8['fp32']['weights_mb']:.0f} to {int8['int8']['weights_mb']:.0f} MB and changed
{int8['n'] - int8['agreement']['same_label']} of {int8['n']:,} dev labels
(dev macro-F1 {int8['macro_f1_int8_minus_fp32']:+.3f}).

**Export check.** These exact files were reloaded on a CPU (torch {check['torch']}) and run on the
dev split: {check['labels_changed']} of {check['n']:,} labels differ from the fp32 dev predictions
saved by the Kaggle CPU benchmark of the same weights.

{serving}## Limitations

- **Not shown to match the teacher.** The test interval is too wide to tell "about the same" from
  "clearly worse".
- **Weaker on hedges.** It finds fewer uncertain mentions than the teacher on test.
- **Dev numbers are optimistic** (see above). One trained model, seed {run['seed']}.
- **One corpus.** Case reports from the literature, not EHR notes. On NegEx's discharge-summary
  sentences (negation only) it stays close to the teacher.
- Dates, durations, lab values, outcomes and times were out of scope. The entity span must be
  given; this model does not find entities.

## Licence and attribution

Weights released under CC BY 4.0, the licence of the MACCROBAT training data (MACCROBAT2020,
figshare, [10.6084/m9.figshare.9764942.v2](https://doi.org/10.6084/m9.figshare.9764942.v2)).
The base model, PubMedBERT, is MIT-licensed.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo-id", default="intrinsicvardhan/clinical-context-pubmedbert-6l")
    ap.add_argument("--card-only", action="store_true",
                    help="only rewrite README.md (uses results/distill/E/export_check.json)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.card_only:
        check = _j(D / "E" / "export_check.json")
    else:
        for name in FILES:
            shutil.copy2(args.src / name, args.out / name)
        check = verify(args.out)
    print(json.dumps(check, indent=1))
    (args.out / "README.md").write_text(model_card(args.out, check, args.repo_id),
                                        encoding="utf-8", newline="\n")  # same bytes on any OS
    print("wrote", args.out)


if __name__ == "__main__":
    main()
