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
| 2 | Baselines: majority class, medspaCy ConText (default rules, then rules extended from train errors); macro-F1 with document-level bootstrap CIs; subset scores | in progress |
| 3 | Fine-tuned transformer; learning curve (50 → all labels, several seeds) against ConText | |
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

Source: `results/dev/*.json`. ConText's HYPOTHETICAL category maps to *uncertain*, chosen on train (macro-F1 0.586 vs 0.581 for *present*; `results/train/`). Test numbers are not computed yet.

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
results/                 metrics JSON per split and method (committed)
notebooks/               EDA and analysis
```
