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
| 1 | Dataset: (sentence, entity) → present / absent / uncertain; document-level 140/30/30 split; EDA | next |
| 2 | Baselines: majority class, NegEx-style rules, medspaCy ConText; macro-F1 with bootstrap CIs | |
| 3 | Fine-tuned transformer; learning curve (50 → all labels, several seeds) against ConText | |
| 4 | Error analysis; out-of-domain check on BioScope | |
| 5 | FastAPI service (`POST /context`), tests, Docker | |

No results yet. Every number in this README will come from a run in this repo.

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
uv run pytest
uv run ruff check .
```

On Colab or Kaggle, set `CLINICAL_INSIGHTS_DATA` to a writable folder.

## Layout

```
src/clinical_insights/   installable package (data/, later context/, api/)
tests/                   pytest
data/manifest.json       SHA-256 of every raw file (data/raw/ is not committed)
notebooks/               EDA and analysis
```
