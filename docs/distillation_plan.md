# Phase 5: knowledge distillation (plan)

Status: plan, agreed 2026-12-21. Nothing here is a result yet. FastAPI moves to phase 6 so it
can serve the student as well as the teacher.

## Questions

1. How small and fast can a context classifier get while staying within **0.03 macro-F1** of
   the published PubMedBERT teacher?
2. Does distillation beat **fine-tuning the same student on gold labels alone**? (The control
   that matters: without it a good student could just mean "small models are fine here".)
3. Does a teacher that never saw an example (**out-of-fold**) teach better than the published
   teacher's in-sample outputs?

## What is distilled

    loss = α · T² · KL(teacher_T ‖ student_T) + (1 − α) · CE(gold, student)

The student learns from the gold label and from the teacher's probabilities over the three
labels. The temperature T flattens both distributions so the small probabilities ("dark
knowledge") count; T² keeps the gradient scale comparable across temperatures. T and α are
chosen on dev.

## Teacher signal: out-of-fold logits (decided), in-sample as the control

Dev diagnostics of the published teacher (cached dev scores, n = 1,748; nothing tuned):

- Only mildly overconfident: ECE 0.0195, NLL 0.125; temperature scaling fits T ≈ 1.9 and
  holds up under a 2-fold document split (held-out NLL 0.10 → 0.07 and 0.15 → 0.10).
- The non-argmax mass is where the ambiguity is: median 1 − confidence is 6.4e-5 for gold
  *present*, 1.2e-2 for gold *uncertain*, 3.6e-3 on errors. On errors the gold label is the
  runner-up in 30 of 37.

So outputs on **unseen** examples carry useful dark knowledge. Distillation, though, queries the
teacher on **train**, which it was fitted to (the published run, seed 0, kept its final epoch:
best epoch 4 of 4). Memorisation can erase exactly the doubt we want, most of all on the
inconsistently annotated cases (57 of 96 dev+test errors). Temperature only rescales what is in
the logits; it cannot restore what memorisation removed. Hence:

- **Out-of-fold (main):** 5 teachers, each trained on 4/5 of the training *documents* with the
  published recipe frozen (batch 16, lr 3e-5, max length 192, 4 epochs, last epoch kept, no
  dev-based stopping); each labels only the fold it never saw. Folds split by document and
  balanced for the 164 *uncertain* labels. Each fold teacher's dev macro-F1 is reported.
- **In-sample (control):** the published teacher (Hub revision `2b1879d`) run over train.
- **Step 0 diagnostic:** the dev checks above repeated on train, for both signals: confidence
  distribution, non-argmax mass on gold *uncertain*, and runner-up agreement on examples the
  teacher gets wrong. This explains whatever experiment A finds.

## Students

| Student | Params | Why |
|---|---|---|
| PubMedBERT-6L (teacher with layers 0, 2, …, 10 kept) | ≈67M (estimate) | same tokenizer, DistilBERT-style start |
| `nreimers/MiniLM-L6-H384-uncased` (MIT) | 22.7M | small, general domain |
| `nlpie/tiny-biobert` (MIT) | 13.9M | tiny, biomedical (cased BioBERT vocabulary: checked) |

Teacher: 109.5M. Every student gets the `[E]` / `[/E]` marker tokens; distillation happens on
label probabilities, so different tokenizers are fine.

## Experiments (every choice on dev)

| | What | Runs |
|---|---|---|
| 0 | Teacher outputs on train: in-sample and 5-fold out-of-fold; Step 0 diagnostics | 1 inference pass + 5 teacher trainings |
| A | Out-of-fold vs in-sample signal, one student, fixed T and α | 2 × 3 seeds |
| B | T ∈ {1, 2, 4} × α ∈ {0.5, 0.9}, one student, winning signal | 6 × 3 seeds + gold-only × 3 |
| C | 3 students × {gold-only, distilled} × 3 seeds (PubMedBERT-6L reused from B) + lr check | 12 + 12 |
| D | *Optional:* add teacher-labelled span-perturbed copies; boundary robustness | 3–6 |
| E | int8 dynamic quantisation of the teacher and best student (CPU) | no training |

Speed is measured on CPU with a fixed thread count, at batch 1 and 32, after warm-up, as the
median of repeated runs: ms per entity, entities per second, size on disk, peak memory.

## Decisions recorded as the experiments ran

- **Step 0** (results/distill/teacher_signal.json): in-sample and out-of-fold outputs are
  equally peaked (median other-label mass about 6.6e-5 to 7.4e-5); they differ in *which*
  label on 274 training examples, mostly the hard ones (gold *uncertain* accuracy 0.963
  in-sample vs 0.396 out-of-fold).
- **A** (results/distill/A_pubmedbert6l): dev macro-F1 means over 3 seeds: gold-only 0.833,
  in-sample 0.859, out-of-fold 0.834. In-sample beat gold-only in all 3 seeds (+0.025 to
  +0.028; each seed's CI crosses 0), all of it in *uncertain* F1 (26 dev examples).
  The winning signal for B is therefore **in-sample**. Several runs kept their last epoch,
  so B uses 8 epochs.
- **B rule, fixed before the runs:** PubMedBERT-6L, in-sample signal, 8 epochs, best dev
  epoch, seeds 0-2; plus gold-only at 8 epochs so the effect of epochs is separated from
  the effect of the teacher. The (T, alpha) with the highest mean dev macro-F1 over the 3
  seeds is carried forward to C; all settings are reported with their seed spread.
- **B** (results/distill/B, summary in results/distill/B_summary.json; built from `6134e46`):
  dev macro-F1 mean (min-max) over seeds 0-2:

  | Setting | Mean | Range | Uncertain F1 | vs gold-only, per seed (paired) |
  |---|---|---|---|---|
  | gold-only, 8 epochs | 0.852 | 0.826-0.875 | 0.690 | - |
  | T1, α 0.5 | 0.848 | 0.817-0.867 | 0.679 | -0.016, +0.013, -0.009 |
  | T1, α 0.9 | 0.859 | 0.815-0.883 | 0.701 | +0.008, +0.024, -0.011 |
  | T2, α 0.5 | 0.865 | 0.846-0.875 | 0.716 | -0.000, +0.021, +0.020 |
  | **T2, α 0.9** | **0.870** | **0.857-0.885** | **0.725** | +0.010, +0.004, +0.041 |
  | T4, α 0.5 | 0.863 | 0.847-0.878 | 0.716 | -0.028, +0.009, +0.052 |
  | T4, α 0.9 | 0.862 | 0.839-0.874 | 0.708 | -0.036, +0.018, +0.048 |

  By the rule, **T = 2, α = 0.9** goes to C. Caveats: gold-only at 8 epochs (0.852) is
  well above gold-only at 6 epochs in A (0.833), so about half of A's apparent teacher
  gain was training length. The winner's +0.018 over gold-only is the best of six on
  the same dev set, so it is optimistic; only one seed's 95% CI excludes 0. The steadiest
  effect is a narrower seed range (lowest seed 0.857 vs 0.826), not a higher best seed.
  Gold-only in C therefore also trains for 8 epochs.
- **C rule, fixed before the runs:** students MiniLM-L6 (`nreimers/MiniLM-L6-H384-uncased`;
  6 layers, hidden 384, uncased) and tiny-biobert (`nlpie/tiny-biobert`; config: 4 layers,
  hidden 312, cased vocabulary of 28,996; its README's "768" contradicts its config).
  PubMedBERT-6L is not rerun: B's gold-only and T2_a0.9 runs are its two arms.
  1. Learning rate per small student (3e-5 was tuned for BERT-base): lr in {3e-5, 1e-4,
     3e-4}, gold-only, 8 epochs, seeds 7 and 8; the highest mean dev macro-F1 wins (ties:
     the smaller lr). Gold-only so the choice cannot favour distillation; seeds 7-8 so the
     main runs are not the runs the lr was picked on.
  2. Main runs at that lr: gold-only vs distilled (in-sample, T = 2, alpha = 0.9),
     8 epochs, best dev epoch, seeds 0-2. Reported per student: params, mean and range,
     per-label F1, paired difference per seed.
  3. Carried to E (quantisation, speed) and the final test: PubMedBERT-6L distilled, plus
     the smallest student whose better arm has mean dev macro-F1 >= 0.831 (the published
     teacher's dev 0.861 minus the 0.03 margin), in that better arm.
- **C** (results/distill/C, summary in results/distill/C_summary.json; built from `6134e46`;
  T4 GPU). Learning rates chosen: MiniLM 3e-5 (gold-only means 0.787 / 0.784 / 0.605 at
  3e-5 / 1e-4 / 3e-4; 3e-4 collapsed, uncertain F1 0 in one seed), tiny-biobert 1e-4
  (0.795 / 0.803 / 0.762). Dev macro-F1, seeds 0-2:

  | Student | Params | s / run | Gold-only | Distilled | Uncertain F1 (gold / dist.) | Distilled − gold, per seed |
  |---|---|---|---|---|---|---|
  | PubMedBERT-6L (from B) | 66,958,851 | 283 | 0.852 (0.826-0.875) | 0.870 (0.857-0.885) | 0.690 / 0.725 | +0.010, +0.004, +0.041 |
  | MiniLM-L6-H384 | 22,715,139 | 143 | 0.785 (0.768-0.797) | 0.799 (0.790-0.810) | 0.517 / 0.555 | +0.013, +0.005, +0.022 |
  | tiny-biobert | 13,875,699 | 122 | 0.802 (0.769-0.826) | 0.793 (0.777-0.816) | 0.578 / 0.556 | +0.005, +0.017, −0.049 |

  No small student reaches 0.831, so by the rule **only PubMedBERT-6L distilled** goes to E
  and the final test. The drop from 67M to 23M or 14M parameters is about 0.07 macro-F1,
  almost all in *uncertain* and *absent*. Distillation nudged MiniLM up in every seed (no CI
  excludes 0) and was mixed for tiny-biobert (one seed significantly worse); T and alpha were
  tuned on PubMedBERT-6L, not on these students. GPU training time fell only about 2x for
  4-19x less layer compute: training at batch 16 is dominated by overhead, so it says
  nothing about inference speed, which E measures on CPU.
- **E rule, fixed before the run** (kaggle/kernel_final, `context/bench.py`):
  1. The final student is retrained once with its weights saved: PubMedBERT-6L, in-sample,
     T = 2, alpha = 0.9, 8 epochs, best dev epoch, **seed 0** (chosen now, not after
     seeing results). GPU training is not bit-for-bit repeatable, so its dev score is
     reported next to B's seed 0 (0.884).
  2. int8 dynamic quantisation of that student and of the published teacher, scored on
     dev on CPU: macro-F1, label agreement with fp32, size.
  3. CPU speed of the teacher and all three students, fp32 and int8: random weights
     (speed depends on the architecture only), each model with its own tokenizer, 256 dev
     examples spread evenly, a fixed thread count, one warm-up pass, median of 5 passes,
     batch 1 and 32; one process per measurement for peak memory.
  4. The final test then scores the fp32 student (primary non-inferiority claim against
     the teacher) and its int8 version (secondary), whatever the int8 dev result is.

## Evaluation discipline

- The test split is already spent on the teacher, so students, T, α and epochs are all chosen
  on dev.
- Before scoring, a final-comparison plan is committed. Then the chosen student(s) are scored
  once on test and on NegEx.
- Primary claim is **non-inferiority**: the lower bound of the paired 95% CI for
  (student − teacher) macro-F1 must be above −0.03.

## Build order

1. `context/distill.py`: the loss with tests (α = 0 is cross-entropy, α = 1 is pure KL, the T²
   factor), and the training loop reusing `train.py`.
2. Document-level folds (test: no document in two folds; every fold has *uncertain* labels),
   layer truncation (test: kept weights identical), and the Step 0 diagnostics.
3. Kaggle kernel for step 0 (no secrets, so it runs from the CLI), then A to D (live W&B, so
   started from the Kaggle editor).
4. `context/bench.py` for latency and size.
5. `notebooks/05_distillation.ipynb`, README section, best student on the Hub (private first).

Compute: roughly 1.5–2 GPU hours on free Kaggle. Nothing paid.

## Risks

- Small students may collapse on *uncertain* (164 training labels).
- Fold teachers are weaker than the published teacher (80% of the data each).
- Distillation may not beat gold-only training. That is a reportable result, not a failure.
