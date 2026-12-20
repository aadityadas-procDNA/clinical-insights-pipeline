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

**Answer so far:**
- **On the held-out test split**, PubMedBERT fine-tuned on all 8,979 training examples clearly beats ConText rules extended from training errors: macro-F1 **0.826 against 0.638**. The paired difference is +0.188, 95% CI [+0.080, +0.276]. This was the pre-registered comparison.
- **On dev, the model needs roughly 500–1,000 labels to get ahead of the rules.** Below about 200 labels the rules win.

## Plan

| Phase | What | Status |
|---|---|---|
| 0 | Repo, uv environment, data download with checksums, reused brat parser | done |
| 1 | Dataset: (sentence, entity) → present / absent / uncertain; document-level 140/30/30 split; EDA | done |
| 2 | Baselines: majority class, medspaCy ConText (default rules, then rules extended from train errors); macro-F1 with document-level bootstrap CIs; paired comparisons; subset scores | done |
| 3 | Fine-tuned transformer; learning curve (50 → all labels, several seeds) against extended ConText; final test evaluation | done |
| 4 | Error analysis; boundary-shift robustness (NER spans ≠ gold spans); out-of-domain check on BioScope | error analysis done |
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

### Learning curve: fine-tuned PubMedBERT (dev)

PubMedBERT (BERT-base, ~110M parameters, pretrained on PubMed) with entity markers, classifying from the `[E]` hidden state. Each size is a random sample of the train split, 3 seeds; best epoch chosen on dev. Trained on a Kaggle T4 from commit `9c6ab2b` (`results/curve/pubmedbert/`, summary in `results/dev/curve_pubmedbert.json`, plots in `notebooks/02_learning_curve.ipynb`).

| Training examples | Mean macro-F1 (3 seeds) | Range | Seeds clearly better / worse than extended ConText |
|---|---|---|---|
| 50 | 0.411 | 0.329–0.458 | 0 / 3 |
| 100 | 0.459 | 0.319–0.577 | 0 / 3 |
| 200 | 0.579 | 0.543–0.627 | 0 / 2 |
| 500 | 0.724 | 0.675–0.753 | 0 / 0 |
| 1,000 | 0.792 | 0.734–0.854 | 2 / 0 |
| 2,000 | 0.796 | 0.779–0.812 | 1 / 0 |
| 8,979 | 0.855 | 0.846–0.861 | 3 / 0 |

"Clearly" = the paired-bootstrap 95% CI of the macro-F1 difference excludes 0 (extended ConText: 0.682).

- **Crossover.** Below ~200 labels the model is worse than the rules (8 of 9 runs clearly worse at 50–200). At 500 labels the mean (0.724) is above extended ConText, but no single run is clearly better. From 1,000 labels on, most runs are clearly better. With all 8,979 labels the gain is +0.16 to +0.18 macro-F1, and every seed is clearly better.
- **Absent is learned early, uncertain late.** Absent F1 passes extended ConText (0.748) at about 200–500 labels (mean 0.853 at 500). Uncertain F1 needs about 500 labels just to match it (0.335 vs 0.324) and reaches 0.690 with all data. A random 500-example sample holds only about 8–12 uncertain examples.
- **Vocabulary, not only scope.** With all data, absent recall for negations *without* a textbook cue is 0.867, against 0.514 for extended ConText. In mixed-label sentences it is 0.926 against 0.767.
- **The low end is limited by data, not by early stopping (tested).** Every run first predicts "present" for everything for a few epochs, and early stopping (patience 5) ended two small runs while they were still in that phase: seed 1 at n=50 and at n=100, whose samples held 1 and 2 absent examples. All 12 runs at n ≤ 500 were rerun without early stopping (`--patience 0`, every planned epoch, logged live to W&B; `results/curve/pubmedbert_patience0/`). Those two runs stay at "present" for all 30 epochs. 9 of 12 runs reach the same best score at the same epoch. The per-size means move by at most 0.0013, and no clearly better/worse verdict changes. The few differences of up to 0.004 come from non-deterministic GPU arithmetic: same-seed runs agree closely but not bit for bit.

## Final test evaluation: plan (fixed before scoring)

This plan was committed before any method was scored on test. Results will be reported against it, whatever they show.

- **Split:** test, 30 documents, 1,786 in-scope examples (1,599 present, 158 absent, 29 uncertain). Scored once, with `--final`.
- **Methods, frozen as of this commit:**
  - `majority`
  - `context` (medspaCy defaults)
  - `context_hyp_present`
  - `context_extended` and its two ablations
  - `pubmedbert`: the full-data model, seed 0, loaded from the Hub at revision `2b1879d`
- **Primary comparison:** `pubmedbert` against `context_extended`, as the macro-F1 difference with a paired document-level bootstrap (2,000 resamples). "Clearly better" means the 95% CI excludes 0.
- **Secondary comparison:** `context_extended` against `context`. Do rules written from training-split errors carry over to unseen documents?
- **Also reported:** per-label F1, the confusion matrix, and the scope/vocabulary subsets, as on dev.
- **Known limits, stated in advance:**
  - Only one fine-tuned model is scored. The 3 seeds ranged 0.846–0.861 on dev, and only seed 0's weights were kept.
  - The EDA found test has a smaller share of absent/uncertain examples in mixed-label sentences (63%, against 76–80% in train and dev), so test may be slightly easier for both kinds of method.
- **No changes afterwards.** No method, threshold or rule changes after scoring; any later idea needs new data to evaluate.

## Final test results (in scope, n = 1,786, 30 unseen documents)

The plan above was committed (`8de0d25`) before scoring. Each method was scored once (`results/test/*.json`).

| Method | Macro-F1 [95% CI] | Accuracy | Absent F1 | Uncertain F1 | Absent recall: with / without textbook cue | Absent recall, mixed-label sentences |
|---|---|---|---|---|---|---|
| Majority ("present") | 0.315 [0.310–0.319] | 0.895 | 0.000 | 0.000 | 0.000 / 0.000 | 0.000 |
| ConText, default rules | 0.577 [0.514–0.659] | 0.921 | 0.655 | 0.118 | 0.965 / 0.389 | 0.622 |
| ConText, extended | 0.638 [0.572–0.713] | 0.933 | 0.721 | 0.227 | 0.953 / 0.514 | 0.714 |
| &nbsp;&nbsp;triggers only | 0.610 [0.545–0.688] | 0.911 | 0.653 | 0.227 | | |
| &nbsp;&nbsp;type rule only | 0.599 [0.535–0.679] | 0.937 | 0.712 | 0.118 | | |
| **PubMedBERT, full data (seed 0)** | **0.826 [0.758–0.885]** | 0.967 | 0.879 | 0.615 | 0.977 / 0.806 | 0.867 |

`context_hyp_present` scores the same as default ConText on test: no hypothetical trigger fires in the test documents. There are 86 absent examples with a textbook cue and 72 without, and 312 examples in mixed-label sentences.

- **Primary comparison:** PubMedBERT minus extended ConText is **+0.188 macro-F1, 95% CI [+0.080, +0.276]**. PubMedBERT was not better in only 0.1% of the paired bootstrap resamples. It is clearly better.
- **Secondary comparison:** extended minus default ConText is +0.061, 95% CI [+0.011, +0.115]. The rules written from training errors carry over to unseen documents, but they only close about a quarter of the gap to the model.
- **Where the gap comes from** (the same pattern as on dev):
  - **Vocabulary:** on absent entities without a textbook negation word, recall is 0.806 for the model and 0.514 for the extended rules.
  - **Uncertainty:** uncertain F1 is 0.615 against 0.227.
  - With a textbook cue, all three methods find over 95% of negations.
- **Dev to test:** extended ConText drops from 0.682 to 0.638 and PubMedBERT from 0.861 to 0.826. Both lose a little, as expected once nothing on the evaluation set was used to make choices.
- **PubMedBERT's remaining errors** (rows are gold, columns predicted):
  - present → absent / uncertain: 20 / 14
  - absent → present / uncertain: 14 / 2
  - uncertain → present / absent: 6 / 3
  - The error analysis below looks at these.

## Error analysis (PubMedBERT, dev + test)

All 96 errors of the final model were read: 37 of 1,748 on dev and 59 of 1,786 on test. The analysis is descriptive only, and no method changes follow from it.

- **Code and data:** `clinical_insights.context.errors` writes `results/error_analysis/pubmedbert.json`. `results/error_analysis/categories.csv` holds one category per error and a cautious flag on the gold label.
- **The categories are hand-assigned by one reader (Claude, while reading every error), not ground truth.**
- **Notebook:** `notebooks/03_error_analysis.ipynb`.

| Category | Dev | Test | Also wrong for extended ConText | What it is |
|---|---|---|---|---|
| state change | 11 | 16 | 12 | resolved / removed / improved / weaned. Gold varies: "rash resolved" is *present*, "infiltration … absorbed well" is *absent* |
| hedge, inconsistent gold | 8 | 10 | 7 | suspected / suggested / presumed: gold *present* in some documents, *uncertain* in others |
| negative test result | 7 | 5 | 3 | "absence of the flow signal": the test is usually *present*, sometimes *absent* |
| missed negation | 3 | 8 | 6 | lists after "negative for", a long list before "were ruled out", "unremarkable", a cue inside the span |
| planned / hypothetical | 3 | 7 | 8 | planned, scheduled, attempted, "to prevent": gold *uncertain*, model often *present* |
| negated action | 1 | 6 | 5 | "dyspnea was not relieved", "could not be extracted": the entity is present, the model says absent |
| absent vs uncertain | 3 | 3 | 5 | "biopsy to exclude", "did not meet the criteria" |
| other | 1 | 4 | 0 | e.g. "minimal support" read as negation |

What the error analysis shows:

- **57 of 96 errors fall where the gold labels are inconsistent.** These are the first three rows: the same wording is labelled differently in different documents, so no model can match both conventions. The gold label itself looks debatable or doubtful for 11 errors.
- **Real model misses remain.** Negation spreading over lists and long distances, and lexical negation, cause 11 errors; extended ConText gets 5 of those 11 right. Scope also goes wrong the other way: when the negation targets an action ("not relieved"), the model marks the entity absent.
- **Scope is still the hard part.** Mixed-label sentences have about 5× the error rate of single-label ones: dev 6.6% vs 1.1%, test 9.6% vs 2.0%.
- **The model fixes about 3 rule errors for every one it introduces** (dev 66 vs 19, test 92 vs 31). About half of its own errors are also rule errors.
- **It is overconfident.** 59 of 96 errors were made with confidence ≥ 0.99, and the median confidence of an error is 0.995. Below 0.9 it is right only about half the time, but few predictions fall there. The API should return scores, but they are not calibrated probabilities.

## Model on Hugging Face

The full-data model (seed 0) is public at [`intrinsicvardhan/clinical-context-pubmedbert`](https://huggingface.co/intrinsicvardhan/clinical-context-pubmedbert). Its card shows both dev and test results.

```bash
pip install "clinical-insights-pipeline[model] @ git+https://github.com/aadityadas-procDNA/clinical-insights-pipeline"
```

```python
from clinical_insights.context.model import ContextClassifier
clf = ContextClassifier.load("intrinsicvardhan/clinical-context-pubmedbert")   # or a local folder
clf.predict([{"sentence": "No fever.", "start": 3, "end": 8}])
```

- **Format.** `model.safetensors` (plain tensors; a pickled `.pt` can run code when loaded), `config.json` (labels, `max_length`, the encoder's architecture config) and the tokenizer. Loading builds the encoder from that config, so the base model's weights are never downloaded. `train.py --save-model` writes this format directly.
- **Export.** `uv run python -m clinical_insights.context.export --src <checkpoint> --out outputs/hub/context-pubmedbert` converts an older `.pt` checkpoint and writes the model card from `results/`. It then reloads the exported files and re-predicts the dev split. Result: the same prediction as the Kaggle run for all 1,748 examples (`results/curve/pubmedbert/export_check.json`).
- **Publish.** `hf upload intrinsicvardhan/clinical-context-pubmedbert outputs/hub/context-pubmedbert .` The repo was first uploaded private, then made public after review.
- **Licence.** The weights are CC BY 4.0, inherited from the MACCROBAT training data. PubMedBERT itself is MIT.

## Experiment tracking (MLflow and W&B)

There are two views of the same committed `results/` files. Neither is the record.

| | Local MLflow server | Weights & Biases (CoreWeave Forge), private project |
|---|---|---|
| Use | Browse and compare runs here; later, a model registry for the API | **Live** curves from Kaggle jobs while they run |
| Gets data from | `clinical_insights.tracking` (sync from `results/`) | `train.py --wandb-project` (live) and `clinical_insights.tracking_wandb` (backfill from `results/`) |

### W&B

```powershell
uvx wandb login                                   # once, in your own terminal; key goes to ~/_netrc
$env:WANDB_BASE_URL = "https://api.forge.coreweave.com"
uv run python -m clinical_insights.tracking_wandb --entity intrinsicvar-thapar-university   # backfill, repeatable
```

- **Live logging.** `train.py --wandb-project clinical-insights-pipeline` logs one point per epoch: training loss, dev macro-F1 and per-label F1. Runs are grouped by training-set size. The run's W&B id is written into its results JSON, so the backfill skips it.
- **Backfill.** Each run id comes from the file's path and content. Unchanged files are skipped, and a changed file's run is replaced. Summary keys (`final/dev_macro_f1`, `final/dev_absent_f1`, …, `n_train`) are the same for live and backfilled runs, and rule baselines have `n_train = 0`, so one scatter plot of F1 against `n_train` shows the whole learning curve.
- **On Kaggle** the key comes from a Kaggle Secret, `WANDB_API_KEY`, attached to the notebook. It is never in the dataset. `kaggle/kernel/run_curve.py` stops immediately if the secret is missing.

### MLflow

**Tracking server (recommended).** One process owns the database and the artifact store, and every client (this laptop now, a training job later) talks to it over HTTP:

```powershell
# terminal 1: start the server and leave it running (UI at http://127.0.0.1:5000)
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000 --workers 1

# terminal 2: sync results/*.json into it (repeatable)
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
uv run python -m clinical_insights.tracking
```

- `--backend-store-uri` is where run metadata (params, metrics, tags) lives.
- `--artifacts-destination` is where files live. The server proxies uploads and downloads (experiment artifact location `mlflow-artifacts:/…`), so clients never need access to its disk.
- `--host 127.0.0.1` keeps it reachable from this machine only. It has no login, so don't bind it to `0.0.0.0`.

**Without a server.** Run `uv run python -m clinical_insights.tracking` with `MLFLOW_TRACKING_URI` unset; it writes straight to `mlflow.db`. Then view it with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`. Don't mix the two modes on the same `mlflow.db`: a server-created experiment stores artifacts at `mlflow-artifacts:/`, which only resolves through a server.

The committed `results/` files are the source of truth and MLflow is a local view rebuilt from them (`mlflow.db` and `mlartifacts/` are not committed). Training runs on temporary Kaggle sessions, so a tracking database that lived only there would be lost. Each MLflow run stores its source file's path and SHA-256: unchanged files are skipped and changed files replace their run. Rule baselines (`kind=rules`) and transformer runs (`kind=transformer`, with per-epoch dev macro-F1 and training loss) sit in one experiment, `context-detection`, so they can be compared side by side.

## Data

| Corpus | Use | Licence | Source |
|---|---|---|---|
| MACCROBAT2020 | train / dev / test | CC BY 4.0 | figshare, DOI [10.6084/m9.figshare.9764942.v2](https://doi.org/10.6084/m9.figshare.9764942.v2) |
| BioScope | out-of-domain test (phase 4) | CC BY 2.0 (as tagged on `bigbio/bioscope`) | to be added |

MACCROBAT's context labels are `POLARITY` attributes on events: `NEG` → absent; `UNCERTAIN`, `MAYBE_POS`, `MAYBE_NEG` → uncertain; everything else → present.

## Licence

- **Code:** MIT (`LICENSE`).
- **Data:** MACCROBAT2020 is CC BY 4.0 and is not redistributed here (`data/raw/` and `data/processed/` are not committed). Committed results, notebooks and `results/error_analysis/categories.csv` quote short excerpts from it, with attribution under that licence.
- **Model weights** on Hugging Face: CC BY 4.0, following the training data.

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
src/clinical_insights/   installable package: data/ (corpora), context/ (rules, model.py classifier,
                         train, export, metrics, evaluation), tracking.py (MLflow), later api/
tests/                   pytest
data/manifest.json       SHA-256 of every raw file (data/raw/ is not committed)
data/splits/             document ids per split and the scope rule (committed)
results/                 metrics JSON per split and method (committed); results/curve/<model>/ for training runs
kaggle/                  build_dataset.py (wheel + data + commit for the private Kaggle dataset);
                         kernel/ Kaggle entry point for GPU training
notebooks/               EDA and analysis
```
