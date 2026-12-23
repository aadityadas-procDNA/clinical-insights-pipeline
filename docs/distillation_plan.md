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

Dev diagnostics of the published teacher (cached dev scores, n = 1,748; nothing tuned;
source: `results/distill/teacher_signal.json`, key `dev_published_teacher`):

- Only mildly overconfident: ECE 0.0195, NLL 0.125; temperature scaling fits T ≈ 1.9 and
  holds up under a 2-fold document split (held-out NLL 0.10 → 0.07 and 0.15 → 0.10; key
  `calibration_temperature.two_half_document_split`, added after step 0 so the check is
  reproducible; the out-of-fold train logits give T 2.0 and 2.2 the same way).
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
- **E results** (built from 3558150; `results/distill/E/`; Kaggle, CPU: Intel Xeon @ 2.00GHz,
  4 logical CPUs, 4 threads, torch 2.11, x86 quantised engine):
  1. Retrained student: dev macro-F1 0.8841 (kept epoch 5) vs B's seed 0 0.8845 (kept epoch
     6). Same config and seed, so the gap is GPU non-determinism. Uncertain F1 0.766.
     Dev-only caveat: this is the best of six B settings and the best epoch, both picked
     on dev, so 0.884 is optimistic; the published teacher scores 0.861 on the same dev.
  2. int8 on dev (CPU, n = 1,748):

     | model | fp32 macro-F1 | int8 macro-F1 | int8 - fp32 | labels changed | fp32 MB | int8 MB |
     |---|---|---|---|---|---|---|
     | student (PubMedBERT-6L) | 0.884 | 0.859 | -0.025 | 7 | 253 | 132 |
     | teacher (Hub 2b1879d) | 0.861 | 0.845 | -0.015 | 8 | 418 | 173 |

     The student's drop is almost all in uncertain: recall 18/26 -> 15/26 (F1 0.766 ->
     0.682). Mean probability shift is small (student 0.003, teacher 0.046), but the
     student has one example whose probability moves by 0.97. With 26 uncertain examples,
     three flips move macro-F1 by about 0.03, so this is noisy.
  3. CPU speed (ms per entity, median of 5 passes over 256 dev examples; random weights):

     | model | params* | MB fp32 / int8 | batch 1 fp32 / int8 | batch 32 fp32 / int8 |
     |---|---|---|---|---|
     | teacher 12L-768 | 108.9M | 415 / 173 | 104.4 / 43.5 | 85.7 / 71.2 |
     | PubMedBERT-6L | 66.4M | 253 / 132 | 52.5 / 22.4 | 44.3 / 36.8 |
     | MiniLM-L6-H384 | 22.6M | 86 / 56 | 17.4 / 13.0 | 15.9 / 14.0 |
     | tiny-biobert | 13.8M | 53 / 40 | 9.2 / 7.8 | 8.7 / 8.2 |

     \* without the unused pooler, so slightly below the training counts (66,958,851 for
     PubMedBERT-6L). Pass-to-pass spread was at most 3.5%.
     - Halving the layers halves latency: the student is 2.0x faster than the teacher at
       batch 1 and 1.9x at batch 32 (fp32). With int8 at batch 1 it is 4.7x faster.
     - int8 helps a lot at batch 1 on the 768-wide models (2.3-2.4x), little on the small
       ones (1.1-1.3x), and less at batch 32. For int8, batch 32 is *slower* per entity than
       batch 1. Not measured why; one guess is padding to the longest example in each batch.
     - Peak memory is not reported as a deployment number: the int8 process holds the fp32
       model and its copy while quantising, so its peak is higher than fp32's.
  4. Unchanged by these results: the final test scores the fp32 student (primary) and int8
     (secondary).
- **Final test plan, fixed before any test prediction exists** (committed before the kernel
  `kaggle/kernel_final_test` is pushed; scorer `context/distill_final.py`):
  - *Models.* The teacher (Hub, revision 2b1879d) and the final student from E
    (`distill/E/pubmedbert6l_final/model/insample_seed0`, read from E's Kaggle output),
    each in fp32 and int8 (`bench.quantize_int8`). Nothing is retrained, re-selected or
    re-quantised after this point.
  - *Where.* One Kaggle run on CPU (4 threads), the teacher and the student in the same
    environment, so the comparison is paired on equal terms. int8 runs only on CPU anyway.
  - *Integrity check, before test is read.* All four models first predict dev and are
    compared with E's dev predictions. If fp32 changes more than 2 of 1,748 dev labels,
    the run stops and no test prediction is made. int8 drift is recorded but does not
    stop the run, since different CPUs may run int8 kernels slightly differently.
  - *Data.* MACCROBAT test, in scope (1,786 examples, 30 documents). NegEx: the phase 4
    file and parser, checked by SHA-256, downloaded inside the job. Only ids, labels and
    logits leave it.
  - *Metric and interval.* MACCROBAT: 3-label macro-F1. NegEx: binary macro-F1 (present /
    absent, a predicted uncertain counts as present), as in phase 4. Paired bootstrap, 2,000
    resamples, seed 0, 95% percentile interval; resampling by document on MACCROBAT and
    by sentence on NegEx.
  - *Comparisons, all as (model - teacher fp32), margin 0.03:*
    - **H1 (primary, the one claim):** student fp32 on MACCROBAT test.
    - H2: student int8 on MACCROBAT test.
    - H3: student fp32 on NegEx.
    - H4: student int8 on NegEx.

    H2-H4 are secondary. They are reported with their intervals and no multiplicity
    correction, and support or qualify H1 rather than stand as claims of their own.
  - *Verdict rule* (`distill_final.verdict`), from the interval (lo, hi):
    - lo > 0: non-inferior and better.
    - lo > -0.03 and hi < 0: non-inferior, but worse.
    - lo > -0.03: non-inferior.
    - hi < -0.03: inferior.
    - Otherwise: inconclusive.

    Calling a result "better" after it passes non-inferiority is a fixed sequence and
    needs no correction.
  - *Expectation, from dev* (the same student and teacher, so optimistic): the student
    agrees with the teacher on 1,731 of 1,748 labels, yet the paired interval is about
    0.09 wide (student fp32 +0.024 [-0.019, +0.073]; int8 -0.002 [-0.046, +0.051]). Almost
    all of the width comes from the 26 uncertain examples. Test has 29, so H1 passes only
    if the student roughly matches the teacher; inconclusive is a real outcome. The
    margin stays at 0.03: it was set before any of these numbers were seen.
  - *Also reported, descriptive only:*
    - per-label F1;
    - teacher int8;
    - label agreement with the teacher;
    - the fresh CPU teacher against its published test (0.826) and NegEx (0.972) predictions.
    The comparisons use the fresh teacher, since it shares the student's environment.
  - *Caveats fixed now:* one student seed (dev seeds of this setting ranged 0.857-0.885),
    chosen on dev; test was already used once, for the teacher in phase 3, and is not used
    to choose anything here. Whatever the result, it is reported as it comes: no other
    seed, student, margin or metric afterwards.
- **Final test results** (scored once, 2026-12-22, by the plan committed in 03d9911; kernel
  aadityavardhan/clinical-insights-distill-test v1, CPU Intel Xeon @ 2.00GHz, 4 threads;
  `results/distill/final/scores.json`). **The test split is now spent for distillation too.**
  - *Integrity check:* all four models reproduced E's dev predictions exactly (0 labels
    changed, max logit difference 0.0). The fresh CPU teacher also matched its published
    test and NegEx predictions on every label.
  - *Scores* (95% bootstrap interval):

    | model | MACCROBAT test, 3-label macro-F1 | NegEx, binary macro-F1 |
    |---|---|---|
    | teacher fp32 | 0.826 [0.758, 0.885] | 0.972 [0.964, 0.980] |
    | teacher int8 | 0.828 [0.759, 0.887] | 0.977 [0.969, 0.984] |
    | student fp32 | 0.799 [0.732, 0.866] | 0.965 [0.955, 0.973] |
    | student int8 | 0.776 [0.709, 0.849] | 0.967 [0.958, 0.976] |

  - *Comparisons* (model - teacher fp32, paired):

    | | model | data | difference [95% CI] | verdict |
    |---|---|---|---|---|
    | **H1** | student fp32 | test | -0.027 [-0.105, +0.046] | **inconclusive** |
    | H2 | student int8 | test | -0.049 [-0.129, +0.030] | inconclusive |
    | H3 | student fp32 | NegEx | -0.008 [-0.016, +0.000] | non-inferior |
    | H4 | student int8 | NegEx | -0.005 [-0.013, +0.003] | non-inferior |

    H3's upper bound is +0.0002, so it only just misses "non-inferior, but worse".
  - *Reading* (descriptive, not new claims):
    - On test the student lands below the teacher, where on dev it was above (+0.024). That
      fits the warning written beforehand: the student's setting and epoch were picked on
      dev, so its dev score was optimistic.
    - The gap is mostly in uncertain recall (student 14 of 29, teacher 20 of 29; int8 12)
      and partly in absent recall (135 vs 142 of 158). The student predicts uncertain less
      often (1.2% vs 2.0% of test). Present is the same (F1 0.983 for both).
    - The test interval is wider than dev's (0.15 vs 0.09), so H1 cannot separate "about
      the same" from "clearly worse". This test set cannot settle the question, for the
      reason given in the plan.
    - On NegEx (2,365 sentences, binary), both students are within 0.03 of the teacher,
      with narrow intervals: on plain negation, half the layers loses less than 0.02.
    - int8 does not hurt the teacher on either set (0.828 / 0.977, descriptive), unlike
      on dev (-0.015).

- **Test disagreements, read one by one** (descriptive, after the final test, 2026-12-23).
  Counts come from `distill_final --describe --final`, which reads the committed predictions
  and writes `results/distill/final/disagreements.json`. The pattern of each example is my
  reading of the sentence, recorded in `results/distill/final/disagreement_patterns.csv`;
  it is a judgement, not a measurement.
  - Teacher fp32 and student fp32 give different labels on **41 of 1,786** test examples.
    The teacher matches gold on 20, the student on 20, neither on 1. Counted one example
    at a time, the two models tie; the macro-F1 gap comes from *which* labels each gets.
  - By pattern:

    | pattern | what it looks like | teacher right | student right | neither |
    |---|---|---|---|---|
    | hedge cue | "differential diagnosis included ...", "X versus Y", "presumed to be due to" | 6 | 0 | 0 |
    | hedge word, gold present | "suggested", "inferred", "likely", "suggestive confirmation" | 0 | 4 | 0 |
    | state change | "discontinued", "removed", "cured", "ameliorated", "improved" | 5 | 7 | 0 |
    | failed or refused action | "could not be extracted", "refused", "failed", "cancelled" | 6 | 3 | 1 |
    | negation cue | "negative for", "instead of", "ruling out", "no change ... or expiration" | 3 | 3 | 0 |
    | minimal quantity | "minimal ventilatory support" | 0 | 2 | 0 |
    | other | | 0 | 1 | 0 |
    | total | | 20 | 20 | 1 |

  - **The one systematic difference is the uncertain label, in both directions.** The
    teacher catches all 6 real hedges the student misses. The student is right on all 4
    hedge words where gold says present. That is a single behaviour: the student needs more
    before it says *uncertain*. The same behaviour shows on dev, with the opposite effect:

    | | gold uncertain | predicted uncertain, teacher / student | correct, teacher / student | uncertain F1, teacher / student |
    |---|---|---|---|---|
    | dev | 26 | 26 / 21 | 18 / 18 | 0.692 / 0.766 |
    | test | 29 | 36 / 22 | 20 / 14 | 0.615 / 0.549 |

    On dev, predicting uncertain less often only removed false alarms, so uncertain F1 went
    up. On test it also lost 6 real hedges, so it went down. Divided over three labels, the
    uncertain F1 difference is about +0.025 of macro-F1 on dev and -0.022 on test, most of
    each macro-F1 gap (+0.024 and -0.027).
  - **Four of the six missed hedges are one sentence:** "The differential diagnosis of
    subcutaneous cyst included epidermal inclusion cyst, thyroglossal duct cyst, branchial
    cleft cyst, and dermoid cyst" (document 28151916, 4 of the 29 gold-uncertain labels,
    which sit in only 16 of the 30 test documents). What-if, not a result: had the student
    labelled those four uncertain, its test macro-F1 would be 0.835 instead of 0.799, above
    the teacher's 0.826. A difference that one sentence can flip is the wide H1 interval
    seen from the inside, and why the bootstrap resamples documents.
  - **State changes and failed or refused actions (22 of 41) follow no single rule in the
    gold labels**, so neither model can be consistently right there (teacher 11, student 10,
    neither 1). In one sentence, "the inflammation ... as well as the fold structure had both
    clearly ameliorated", *inflammation* is gold absent and *fold structure* gold present. In
    one document, "the container could not be extracted" is present and "an attempt to remove
    the object ... was unsuccessful" is absent. A cancelled surgery is present; a refused CT
    is absent.
  - **Negation cues split 3-3.** The student wins two "negative for" and one "instead of".
    The teacher wins "ruling out" and two where a negation word sits nearby but does not
    cover the entity, so gold is present: "no change during inspiration or expiration" and
    "not only PAH, but also a thrombus".
  - So the student is not worse across the board. It differs from the teacher in one
    direction, a higher bar for *uncertain*, and with 26 to 29 uncertain examples per split
    the cost of that bar can change sign from one handful of sentences to the next.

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
