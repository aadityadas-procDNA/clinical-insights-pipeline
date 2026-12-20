# clinical-insights-pipeline

Clinical text insights, built one measured step at a time. Each module answers one question with an experiment and is then served through a FastAPI app.

## Module 1: context detection

An NER model finds "palpitations". Context detection decides how the mention is meant:

| Sentence | Entity | Context |
|---|---|---|
| "The patient reported no recurrence of palpitations" | palpitations | absent |
| "presented with a 6-week history of palpitations" | palpitations | present |
| "possible pericarditis" | pericarditis | uncertain |

**Question:** clinical context rules (ConText) need no training data. A fine-tuned transformer needs labels. How many labelled examples does the model need before it beats the rules, and where does each one fail?

## Plan

| Phase | What | Status |
|---|---|---|
| 0 | Repo, uv environment, data download with checksums, reused brat parser | done |
| 1 | Dataset: (sentence, entity) → present / absent / uncertain; document-level 140/30/30 split; EDA | done |
| 2 | Baselines: majority class, medspaCy ConText (default rules, then rules extended from train errors); macro-F1 with document-level bootstrap CIs; paired comparisons; subset scores | done |
| 3 | Fine-tuned transformer; learning curve (50 → all labels, several seeds) against extended ConText | next |
| 4 | Error analysis; boundary-shift robustness (NER spans ≠ gold spans); out-of-domain check on BioScope | |
| 5 | FastAPI service (`POST /context`), tests, Docker | |

### Decisions so far

- **Scope:** event types never absent or uncertain in the *train* split are out of scope (Date, Duration, Lab_value, Outcome, Time; `data/splits/maccrobat_scope.json`). Decided on train only, so 1 absent test example (Lab_value) and 1 uncertain dev example fall out of scope.
- **Entity marking:** the whole annotated span (median length 1 token; a negation cue sits inside the span in 0.6% of absent examples).
- **Metric:** macro-F1 over the three labels, 95% CI from a document-level bootstrap (examples from one case report are not independent). Accuracy is shown only to illustrate why it misleads.
- **Subsets:** entities in mixed-label vs single-label sentences (scope difficulty); absent entities with vs without a textbook negation word within 6 tokens (vocabulary difficulty).
- **Test discipline:** every choice is made on train/dev; the test split is scored once, for all methods together, at the end (`evaluate.py` refuses `--split test` without `--final`).

## Results (dev split, in scope, n = 1,748)

| Method | Macro-F1 [95% CI] | Accuracy | Absent F1 | Uncertain F1 | Absent recall: with / without textbook cue |
|---|---|---|---|---|---|
| Majority ("present") | 0.319 [0.316–0.322] | 0.918 | 0.000 | 0.000 | 0.000 / 0.000 |
| ConText, default rules | 0.594 [0.517–0.667] | 0.916 | 0.543 | 0.286 | 0.768 / 0.286 |
| ConText + train-derived triggers | 0.640 [0.572–0.709] | 0.923 | 0.638 | 0.324 | 0.939 / 0.571 |
| ConText + type rule | 0.633 [0.562–0.701] | 0.943 | 0.645 | 0.286 | 0.720 / 0.257 |
| **ConText, extended (both)** | 0.682 [0.614–0.746] | 0.952 | 0.748 | 0.324 | 0.866 / 0.514 |

Paired bootstrap against default ConText (same document resamples for both methods):

| Variant | Macro-F1 difference | 95% CI |
|---|---|---|
| + triggers | +0.046 | [+0.007, +0.095] |
| + type rule | +0.039 | [+0.012, +0.069] |
| extended (both) | +0.088 | [+0.034, +0.147] |

Source: `results/dev/*.json`. ConText's HYPOTHETICAL category maps to *uncertain*, chosen on train (macro-F1 0.586 vs 0.581 for *present*; `results/train/`). Test numbers are not computed yet.

**Extended ConText** (`context/rules.py`) adds rules found from default ConText's errors on the *train* split only:
- 15 trigger phrases with at least 4 train misses each (refused, neither, resolved, disappeared, discontinued, suspicion of, ...);
- the default forward-only "was not" rule replaced by a bidirectional one ("X was not observed");
- a type rule: no negation for Diagnostic_procedure, Clinical_event, Coreference (on train, ConText's negations of these were wrong at least 3 times as often as right: 186 vs 7 for procedures). MACCROBAT negates the finding, not the test: "no evidence of recurrence on [CT]" keeps CT present.

Dev was looked at while checking these results, so its extended-ConText number is somewhat optimistic; the test split is the clean measure. Rule tuning stops here. The remaining dev errors are mostly backward triggers whose scope runs to the start of the sentence ("...was treated by [antibiotics], we removed the mass") and annotation choices ("the [tumor] was removed" is *present*). Both go to the phase 4 error analysis.

## Experiment tracking (MLflow)

```bash
uv run python -m clinical_insights.tracking                 # results/*.json -> mlflow.db (repeatable)
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db    # http://127.0.0.1:5000
```

The committed `results/` files are the source of truth and MLflow is a local view rebuilt from them (`mlflow.db` and `mlartifacts/` are not committed). Training runs on temporary Kaggle sessions, so a tracking database that lived only there would be lost. Each MLflow run stores its source file's path and SHA-256: unchanged files are skipped and changed files replace their run. Rule baselines (`kind=rules`) and transformer runs (`kind=transformer`, with per-epoch dev macro-F1 and training loss) sit in one experiment, `context-detection`, so they can be compared side by side.

## Data

| Corpus | Use | Licence | Source |
|---|---|---|---|
| MACCROBAT2020 | train / dev / test | CC BY 4.0 | figshare, DOI [10.6084/m9.figshare.9764942.v2](https://doi.org/10.6084/m9.figshare.9764942.v2) |
| BioScope | out-of-domain test (phase 4) | CC BY 2.0 (as tagged on `bigbio/bioscope`) | to be added |

MACCROBAT's context labels are `POLARITY` attributes on events: `NEG` → absent; `UNCERTAIN`, `MAYBE_POS`, `MAYBE_NEG` → uncertain; everything else → present.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                          # creates .venv from uv.lock
uv run python -m clinical_insights.data.download # fetches raw data, checks SHA-256
uv run python -m clinical_insights.data.maccrobat # builds the context dataset
uv run python -m clinical_insights.context.evaluate --method context --split dev
uv run pytest
uv run ruff check .
```

On Colab or Kaggle, set `CLINICAL_INSIGHTS_DATA` to a writable folder.

## Layout

```
src/clinical_insights/   installable package: data/ (corpora), context/ (methods, metrics, evaluation), later api/
tests/                   pytest
data/manifest.json       SHA-256 of every raw file (data/raw/ is not committed)
data/splits/             document ids per split and the scope rule (committed)
results/                 metrics JSON per split and method (committed); results/curve/<model>/ for training runs
kaggle/kernel/           Kaggle entry point for GPU training
notebooks/               EDA and analysis
```
