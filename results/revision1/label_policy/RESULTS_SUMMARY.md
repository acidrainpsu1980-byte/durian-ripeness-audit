# RA3 — Label policy across partitions, batch-held-out arms and deletion controls (revision 1; Reviewer 4, comment 4)

Plan: `docs/ANALYSIS_PLAN_revision1.md`, section RA3 (tag `prereg-revision1`). **Post hoc sensitivity analysis** requested by a reviewer; it
does not replace any registered analysis. Code: `src/revision1/label_policy/`. Tables: this directory. Deviations and additions:
`DEVIATIONS.md`. Regenerate and compare: `bash src/revision1/label_policy/run_label_policy.sh` (or `REV1_LABEL=1 ./run_all.sh`).

Exclusion sets (frozen, `results/v20/question_sets.csv`, nested): **disputed** = 12 sessions whose file-name codes disagree;
**+ log-inconsistent** = 19; **+ harvest signs** = 34 (adds 15 Unripe sessions whose fruit showed softening or aroma at harvest).
Of the 268 evaluation sessions 9, 16 and 31 are in the sets (259, 252 and 237 sessions scored without them).
"Fusion" = equal-weight mean of the session probabilities of the thermal SVM-RBF, the knock CNN and the RGB EfficientNet-B0 probe;
"sound" = the knock CNN. Statistic: pooled session macro-F1 of fusion minus sound, in percentage points (pp).

**Train / score cells.** *all / all*: trained on every session, scored on every session (primary label policy). *all / without*:
trained on every session, the set removed from scoring only. *without / without*: the set removed from every training fold **and** from
scoring ("retrained"). *without / all*: the set removed from training, every session scored (the removed sessions are scored against their
common label by models that never saw a session of the set). Fruit folds never change.

## 1. What was run and where

| part | fits | platform |
|---|---|---|
| thermal SVM-RBF, RGB probe: 10 partitions × (none + 3 sets), 5 outer folds; 60 control draws on p0 | 2 × 100 × 5 fits | Mac (macOS arm64), conda env `durian`: Python 3.12.16, scikit-learn 1.9.1, numpy 2.5.4, pandas 3.1.0; CPU, `OMP_NUM_THREADS=4`, `CAND_NJ=2` |
| knock CNN: 10 partitions × (none + 3 sets) × 5 outer folds (200); 20 draws × 3 sets × 5 folds on p0 (300); leave-one-batch-out none + 3 sets (12) and, as an addition, 60 control draws (180) | 692 fits | GPU host: NVIDIA RTX 3090 Ti, env `flyvis-cuda`: torch 2.14.1+cu130 (CUDA 13.0, cuDNN 9.24.0), numpy 2.5.4, pandas 3.0.6; `cudnn.deterministic=True`; three fits at a time, about 20 s each (3.8 GPU-hours summed) |
| F3 (and R6 by the registered anchored shift): leave-one-batch-out, none + 3 sets (12) and, as an addition, 60 control draws (180) | 192 fits | GPU host, **CPU only** (`CUDA_VISIBLE_DEVICES=""`), env `durian-fm`: Python 3.12, scikit-learn 1.9.1, numpy 2.5.4, pandas 3.1.0; frozen round-5 embeddings `~/durian_r5/emb`; 2 threads |
| evaluation (all tables) | – | Mac, env `durian` |

The shipped primary-partition knock CNN of the paper (and of `results/v20`) was fitted on **CPU**; the shipped fits of the ten partitions
(`intermediate_v14/cnn/`) on the **same GPU host and environment as here**. Following the plan, the ten-partition analysis uses GPU fits for
all ten partitions and reports the shipped CPU fit of p0 beside them. Seeds: every CNN fit uses seed 42 (as shipped); classical models
`random_state=42`; control draws `numpy.default_rng(1000 + draw)`, draw = 1..20; bootstrap 2,000 resamples, seed 42; permutation 20,000, seed 42.

## 2. Reproduction controls (all passed)

| control | result |
|---|---|
| classical refits with no exclusion vs shipped `intermediate_v14/fits/p0..p9` (20 files) | max abs diff = 0 |
| classical refits of p0 (none + 3 sets) vs shipped `results/v20/fits` | max abs diff = 0 |
| `results/v20/results.csv` and `comparisons.csv` (primary partition, CPU knock CNN) recomputed by this pipeline | max abs diff = 0.0e+00 and 1.5e-14 |
| GPU knock-CNN refits with the unchanged exclusion list vs the shipped GPU fits `intermediate_v14/cnn` (50 fits, knock level) | max abs diff = 0 (bit-identical) |
| corrected resampled interval of the main text for fusion vs sound (H1 of `results/v19/comparisons_macro_f1.csv`), from the *all / all* cell with p0 = CPU fit | max abs diff = 0 pp |
| F3 refit with no exclusion vs `results/round6/probe_sessions_with_intake.parquet` (F3, leave-one-batch-out, 590 rows) | max abs diff = 3.8e-15 |
| registered scores of CDR-RO, F3, R6 and the registered contrast R6 − CDR-RO (`results/round6`) recomputed | max abs diff = 0 and 0 |
| knock-CNN inputs on the GPU host: labels and the 106-recording exclusion list rebuilt from the package data | equal (`cnn_verify_inputs.json`); log-mel array verified functionally by the bit-identical refits above |
| clean rerun of all 692 knock-CNN fits in a fresh directory (same host) | 692 arrays, max abs diff = 0; recording probabilities max abs diff = 0 |
| clean rerun of the F3 refits (none + 3 sets) | output file byte-identical |
| clean rerun of the 200 classical refit files and of every table (`LP_REFIT=1 run_label_policy.sh`, fresh directory) | max abs diff = 0; all tables identical (`logs/run_label_policy_refit.log.txt`) |

**Platform difference of the knock CNN (stated as required).** Primary partition, retrained cell, fusion − sound: GPU refit
3.84 / 4.98 / 4.96 pp; shipped CPU fit 3.87 / 5.29 / 4.66 pp
(disputed / + log-inconsistent / + harvest signs). Leave-one-batch-out: the GPU refit of the unchanged M0 network gives CDR-RO = 0.692 against the
registered 0.661 (CPU); 16 of the 104 gated endpoint predictions differ (max difference of a session
probability 0.29). The batch-held-out knock CNN is therefore not numerically stable across platforms, and every retrained
contrast of section 5 is given against the GPU refit (same platform) with the registered CPU reference beside it where it exists.

## 3. (a) Ten partitions × three sets × four train/score cells

Table A1. Fusion − sound, pooled session macro-F1, ten partitions p0–p9 (knock CNN on GPU for all ten). "Corrected resampled" = the
interval of the main text (Nadeau–Bengio corrected t on the 10 × 5 fold differences in macro-F1, n_test/n_train = 0.25). Bootstrap CI of
one partition = fruit-cluster bootstrap, conditional on the fitted predictions.

| train / score | set | sessions scored | sound F1 (mean of 10) | fusion F1 (mean of 10) | fusion − sound, pp: mean (SD) [min, max] | partitions > 0 | partitions whose bootstrap CI excludes 0 | corrected resampled mean [95% CI], pp | p |
|---|---|---|---|---|---|---|---|---|---|
| all / all (primary policy) | none | 268 | 0.814 | 0.833 | 1.85 (1.16) [0.70, 4.60] | 10/10 | 1/10 | 1.86 [-3.02, 6.73] | 0.45 |
| all / without (score-only) | disputed (12) | 259 | 0.816 | 0.837 | 2.06 (1.15) [0.24, 4.44] | 10/10 | 0/10 | 2.06 [-2.79, 6.91] | 0.40 |
| all / without (score-only) | + log-inconsistent (19) | 252 | 0.806 | 0.823 | 1.71 (1.34) [-0.34, 4.17] | 9/10 | 0/10 | 1.62 [-3.57, 6.81] | 0.53 |
| all / without (score-only) | + harvest signs (34) | 237 | 0.810 | 0.824 | 1.46 (1.16) [-0.05, 3.21] | 8/10 | 0/10 | 1.36 [-3.69, 6.41] | 0.59 |
| without / without (retrained) | disputed (12) | 259 | 0.822 | 0.848 | 2.65 (2.12) [-2.49, 4.95] | 9/10 | 3/10 | 2.71 [-2.38, 7.81] | 0.29 |
| without / without (retrained) | + log-inconsistent (19) | 252 | 0.808 | 0.834 | 2.61 (1.74) [0.44, 5.26] | 10/10 | 3/10 | 2.75 [-1.91, 7.41] | 0.24 |
| without / without (retrained) | + harvest signs (34) | 237 | 0.810 | 0.827 | 1.77 (2.30) [-2.09, 5.29] | 8/10 | 2/10 | 1.75 [-3.51, 7.01] | 0.51 |
| without / all | disputed (12) | 268 | 0.807 | 0.830 | 2.26 (2.04) [-2.92, 3.94] | 9/10 | 2/10 | 2.30 [-2.20, 6.80] | 0.31 |
| without / all | + log-inconsistent (19) | 268 | 0.802 | 0.826 | 2.38 (1.63) [0.46, 5.74] | 10/10 | 2/10 | 2.47 [-1.75, 6.70] | 0.25 |
| without / all | + harvest signs (34) | 268 | 0.787 | 0.812 | 2.50 (2.62) [-0.98, 6.63] | 8/10 | 2/10 | 2.45 [-2.61, 7.51] | 0.34 |

Table A2. Fusion − sound per partition (pp). `*` = the fruit-cluster bootstrap 95% CI of that partition excludes zero.

| train / score | set | p0 (CPU, shipped) | p0 | p1 | p2 | p3 | p4 | p5 | p6 | p7 | p8 | p9 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all / without (score-only) | disputed (12) | 2.30 | 1.86 | 2.31 | 2.12 | 0.88 | 1.58 | 1.69 | 2.50 | 3.01 | 0.24 | 4.44 |
| all / without (score-only) | + log-inconsistent (19) | 1.94 | 1.50 | 2.42 | 1.78 | 0.28 | 0.98 | 1.09 | 2.04 | 3.23 | -0.34 | 4.17 |
| all / without (score-only) | + harvest signs (34) | 1.94 | 1.49 | 2.11 | 2.10 | -0.05 | 0.66 | 0.44 | 1.70 | 2.91 | -0.00 | 3.21 |
| without / without (retrained) | disputed (12) | 3.87* | 3.84* | 1.75 | 1.30 | 3.63 | 3.38 | 4.95* | 2.45 | 3.36 | -2.49 | 4.33* |
| without / without (retrained) | + log-inconsistent (19) | 5.29* | 4.98* | 1.45 | 1.87 | 1.92 | 5.26* | 3.29 | 0.44 | 2.07 | 0.56 | 4.22* |
| without / without (retrained) | + harvest signs (34) | 4.66 | 4.96* | -2.09 | 0.63 | 5.29* | 2.78 | 2.21 | -0.09 | 0.68 | 0.46 | 2.88 |

Table A3. Effect of retraining on the same scored sessions: (fusion − sound) retrained minus (fusion − sound) score-only, ten GPU partitions.

| set | change in (fusion − sound), pp: mean (SD) [min, max] | partitions with larger gain after retraining | corrected resampled mean [95% CI], pp | sound F1 change, pp: mean [min, max] | fusion F1 change, pp: mean [min, max] |
|---|---|---|---|---|---|
| disputed (12) | 0.59 (1.84) [-2.73, 3.27] | 5/10 | 0.66 [-3.18, 4.49] | 0.55 [-1.52, 3.00] | 1.13 [-0.77, 3.16] |
| + log-inconsistent (19) | 0.89 (1.99) [-1.59, 4.28] | 7/10 | 1.13 [-2.99, 5.24] | 0.18 [-1.85, 2.49] | 1.07 [-2.29, 5.35] |
| + harvest signs (34) | 0.31 (2.90) [-4.20, 5.34] | 5/10 | 0.39 [-4.70, 5.47] | -0.00 [-4.15, 3.44] | 0.31 [-3.85, 3.09] |

Reading. Under the primary policy the mean-rule fusion exceeds sound by 1.85 pp on average over the ten partitions
(range 0.70 to 4.60; 10/10 positive; corrected interval [-3.02, 6.73]).
After retraining without the questionable sessions the mean gain is 2.65, 2.61 and 1.77 pp
for the three sets (9/10, 10/10 and 8/10 partitions positive), with corrected intervals
[-2.38, 7.81], [-1.91, 7.41] and [-3.51, 7.01] — **every corrected interval
of every cell includes zero**. The 4–5 pp gain of the one-partition analysis (Supplementary Text D.2) is the primary partition's value
(3.84 / 4.98 / 4.96 pp on GPU; rank 3, 2 and 2 of the ten partitions, 1 = largest), not the typical one:
across partitions retraining changes the gain by +0.59, +0.89 and +0.31 pp on average,
with 5, 7 and 5 of ten partitions showing an increase (Table A3). In the retrained cell the bootstrap interval of a single
partition excludes zero in 3, 3 and 2 of ten partitions. The summary with the CPU fit of p0 in place of the GPU fit
(`across_partitions.csv`, manifest `p0cpu_p1to9_gpu`) leads to the same statements.

## 4. (c) Deletion variability: 20 matched random-removal draws per set (primary partition)

Each draw removes from training the same number of sessions as the set, chosen at random among the sessions **not** in the set, matched on
harvest batch × common label (the questionable sessions stay in training); scoring is on the same sessions as the retrained cell. All three
models are refitted for every draw (knock CNN on GPU). No p-value is claimed.

Table C1. Fusion − sound on the primary partition (pp) and its components.

| set | score-only (GPU), pp | questionable removed (GPU), pp | questionable removed (CPU, shipped), pp | 20 random draws, pp: mean (SD) [min, median, max] | draws ≥ questionable (GPU) | draws ≥ questionable (CPU, shipped) | sound F1: questionable / draws mean [min, max] | fusion F1: questionable / draws mean [min, max] |
|---|---|---|---|---|---|---|---|---|
| disputed (12) | 1.86 | 3.84 | 3.87 | 2.11 (1.57) [-0.29, 1.79, 5.06] | 3/20 | 3/20 | 0.820 / 0.833 [0.802, 0.861] | 0.859 / 0.854 [0.829, 0.873] |
| + log-inconsistent (19) | 1.50 | 4.98 | 5.29 | 1.22 (1.57) [-1.45, 1.72, 4.01] | 0/20 | 0/20 | 0.806 / 0.827 [0.797, 0.854] | 0.856 / 0.839 [0.816, 0.863] |
| + harvest signs (34) | 1.49 | 4.96 | 4.66 | 0.56 (0.66) [-0.78, 0.50, 1.99] | 0/20 | 0/20 | 0.803 / 0.832 [0.810, 0.851] | 0.853 / 0.837 [0.815, 0.853] |

The three shipped draws of the strictest set (CPU knock CNN, seeds 1–3; kept as reported, not counted among the 20): -0.62, 0.87, 2.48 pp.

Reading. On the primary partition the gain after removing the questionable sessions (3.84, 4.98, 4.96 pp)
is reached or exceeded by 3, 0 and 0 of the 20 random draws; removing as many random sessions gives
2.11, 1.22 and 0.56 pp on average (SD 1.57, 1.57, 0.66). For the two stricter sets the
primary-partition gain is thus outside the range produced by deleting the same amount of data at random; for the disputed set it is inside
it. Deletion alone moves the difference by about ±1.6 pp (SD) and by up to 5.5 pp between draws. The components show that
sound alone is lower after questionable-set removal than after most random removals (its macro-F1 is reached or exceeded by
18, 19 and 20 of 20 draws), while the fusion macro-F1 is reached or exceeded by 7, 1 and 0 of 20 draws;
the larger difference on this partition therefore reflects a weaker retrained knock CNN as well as a stronger fusion. This control exists for the primary partition only; section 3 shows that the size of the gain on that partition
is not reproduced on the other nine.

## 5. (b) Batch-held-out analyses: CDR-RO, F3, R6 refitted without each set

Population: the 104 round-4 endpoint sessions (Ripe/Overripe), registered anchor rule (W0; the intake sessions used by the R6 shift are
unchanged). Endpoint sessions in the sets: 9 (disputed), 15 (+ log-inconsistent), 15 (+ harvest signs) — the 15 sessions added by the third
set carry the label Unripe and none is an endpoint session, so for F3 and R6 the third set removes the same training rows and the same scored sessions as the second
(identical F3/R6 results); it differs for CDR-RO, whose three-class knock CNN also loses those Unripe recordings.

Table B0. Endpoint sessions by set.

| set | batch | endpoint_sessions | in_set | in_set_ripe | in_set_overripe | scored_without | scored_without_ripe | scored_without_overripe |
|---|---|---|---|---|---|---|---|---|
| disputed (12) | Immature | 34 | 3 | 0 | 3 | 31 | 23 | 8 |
| disputed (12) | Mature | 41 | 2 | 0 | 2 | 39 | 21 | 18 |
| disputed (12) | Overmature | 29 | 4 | 2 | 2 | 25 | 10 | 15 |
| disputed (12) | pooled | 104 | 9 | 2 | 7 | 95 | 54 | 41 |
| + log-inconsistent (19) | Immature | 34 | 3 | 0 | 3 | 31 | 23 | 8 |
| + log-inconsistent (19) | Mature | 41 | 7 | 1 | 6 | 34 | 20 | 14 |
| + log-inconsistent (19) | Overmature | 29 | 5 | 2 | 3 | 24 | 10 | 14 |
| + log-inconsistent (19) | pooled | 104 | 15 | 3 | 12 | 89 | 53 | 36 |
| + harvest signs (34) | Immature | 34 | 3 | 0 | 3 | 31 | 23 | 8 |
| + harvest signs (34) | Mature | 41 | 7 | 1 | 6 | 34 | 20 | 14 |
| + harvest signs (34) | Overmature | 29 | 5 | 2 | 3 | 24 | 10 | 14 |
| + harvest signs (34) | pooled | 104 | 15 | 3 | 12 | 89 | 53 | 36 |

Table B1. Pooled macro-F1 over Ripe/Overripe and paired contrasts (fruit-cluster bootstrap 95% CI, 2,000 resamples; fruit-level permutation p).
In the retrained cells all three arms are trained without the set.

| train / score | set | knock CNN of CDR-RO | n | CDR-RO | F3 | R6 | R6 − CDR-RO, pp [95% CI]; p | F3 − CDR-RO, pp [95% CI]; p |
|---|---|---|---|---|---|---|---|---|
| all / all (primary policy) | none | CPU (shipped, registered) | 104 | 0.661 | 0.692 | 0.759 | 9.9 [-1.1, 20.2]; 0.077 | 3.2 [-7.2, 13.3]; 0.576 |
| all / all (primary policy) | none | GPU refit | 104 | 0.692 | 0.692 | 0.759 | 6.8 [-3.8, 16.8]; 0.182 | 0.0 [-9.2, 9.4]; 0.905 |
| all / without (score-only) | disputed (12) | CPU (shipped, registered) | 95 | 0.657 | 0.694 | 0.757 | 10.0 [-1.2, 20.9]; 0.063 | 3.7 [-6.7, 13.4]; 0.432 |
| all / without (score-only) | disputed (12) | GPU refit | 95 | 0.684 | 0.694 | 0.757 | 7.3 [-4.2, 17.8]; 0.215 | 1.0 [-8.5, 10.5]; 0.955 |
| all / without (score-only) | + log-inconsistent (19) | CPU (shipped, registered) | 89 | 0.649 | 0.682 | 0.761 | 11.2 [-0.4, 22.8]; 0.062 | 3.3 [-7.0, 13.4]; 0.683 |
| all / without (score-only) | + log-inconsistent (19) | GPU refit | 89 | 0.673 | 0.682 | 0.761 | 8.8 [-2.2, 20.1]; 0.150 | 0.9 [-9.2, 11.2]; 0.954 |
| all / without (score-only) | + harvest signs (34) | CPU (shipped, registered) | 89 | 0.649 | 0.682 | 0.761 | 11.2 [-0.4, 22.8]; 0.062 | 3.3 [-7.0, 13.4]; 0.683 |
| all / without (score-only) | + harvest signs (34) | GPU refit | 89 | 0.673 | 0.682 | 0.761 | 8.8 [-2.2, 20.1]; 0.150 | 0.9 [-9.2, 11.2]; 0.954 |
| without / without (retrained) | disputed (12) | GPU refit | 95 | 0.544 | 0.674 | 0.736 | 19.2 [8.2, 30.0]; <0.001 | 13.0 [2.3, 24.1]; 0.022 |
| without / without (retrained) | + log-inconsistent (19) | GPU refit | 89 | 0.547 | 0.617 | 0.728 | 18.0 [4.5, 31.2]; 0.010 | 7.0 [-3.8, 17.9]; 0.221 |
| without / without (retrained) | + harvest signs (34) | GPU refit | 89 | 0.398 | 0.617 | 0.728 | 32.9 [20.5, 44.5]; <0.001 | 21.9 [9.8, 33.1]; 0.002 |
| without / all | disputed (12) | GPU refit | 104 | 0.569 | 0.682 | 0.740 | 17.1 [7.2, 28.3]; 0.002 | 11.3 [0.3, 22.3]; 0.039 |
| without / all | + log-inconsistent (19) | GPU refit | 104 | 0.590 | 0.640 | 0.740 | 15.1 [3.9, 27.1]; 0.020 | 5.0 [-4.8, 15.2]; 0.383 |
| without / all | + harvest signs (34) | GPU refit | 104 | 0.439 | 0.640 | 0.740 | 30.2 [19.3, 41.5]; <0.001 | 20.2 [9.3, 31.4]; 0.002 |

Table B2 (**addition to the plan**, see DEVIATIONS.md). The 20 matched random-removal draws of each set applied to the batch-held-out arms
(all three arms refitted without the random sessions; questionable sessions stay in training).

| set | scored | statistic | trained on all | questionable removed | 20 random draws: mean (SD) [min, median, max] | draws ≥ questionable | draws ≤ questionable |
|---|---|---|---|---|---|---|---|
| disputed (12) | all (n = 104) | CDR-RO macro-F1 | 0.692 | 0.569 | 0.663 (0.050) [0.562, 0.661, 0.731] | 19/20 | 1/20 |
| disputed (12) | all (n = 104) | F3 macro-F1 | 0.692 | 0.682 | 0.703 (0.028) [0.643, 0.706, 0.759] | 15/20 | 5/20 |
| disputed (12) | all (n = 104) | R6 macro-F1 | 0.759 | 0.740 | 0.740 (0.025) [0.699, 0.745, 0.798] | 11/20 | 9/20 |
| disputed (12) | all (n = 104) | R6 − CDR-RO, pp | 6.8 | 17.1 | 7.7 (6.6) [-1.3, 6.6, 23.5] | 2/20 | 18/20 |
| disputed (12) | all (n = 104) | F3 − CDR-RO, pp | 0.0 | 11.3 | 4.0 (6.0) [-5.9, 4.6, 18.8] | 1/20 | 19/20 |
| disputed (12) | without (n = 95) | CDR-RO macro-F1 | 0.684 | 0.544 | 0.660 (0.057) [0.539, 0.668, 0.757] | 19/20 | 1/20 |
| disputed (12) | without (n = 95) | F3 macro-F1 | 0.694 | 0.674 | 0.709 (0.026) [0.652, 0.707, 0.755] | 19/20 | 1/20 |
| disputed (12) | without (n = 95) | R6 macro-F1 | 0.757 | 0.736 | 0.742 (0.024) [0.705, 0.735, 0.799] | 10/20 | 11/20 |
| disputed (12) | without (n = 95) | R6 − CDR-RO, pp | 7.3 | 19.2 | 8.2 (7.1) [-2.4, 8.2, 25.2] | 2/20 | 18/20 |
| disputed (12) | without (n = 95) | F3 − CDR-RO, pp | 1.0 | 13.0 | 4.9 (6.7) [-7.6, 5.4, 21.6] | 2/20 | 18/20 |
| + log-inconsistent (19) | all (n = 104) | CDR-RO macro-F1 | 0.692 | 0.590 | 0.652 (0.049) [0.596, 0.640, 0.750] | 20/20 | 0/20 |
| + log-inconsistent (19) | all (n = 104) | F3 macro-F1 | 0.692 | 0.640 | 0.711 (0.031) [0.634, 0.710, 0.759] | 19/20 | 1/20 |
| + log-inconsistent (19) | all (n = 104) | R6 macro-F1 | 0.759 | 0.740 | 0.755 (0.020) [0.713, 0.758, 0.794] | 17/20 | 3/20 |
| + log-inconsistent (19) | all (n = 104) | R6 − CDR-RO, pp | 6.8 | 15.1 | 10.3 (5.2) [1.2, 11.9, 17.1] | 4/20 | 16/20 |
| + log-inconsistent (19) | all (n = 104) | F3 − CDR-RO, pp | 0.0 | 5.0 | 5.9 (5.6) [-4.1, 5.3, 16.4] | 10/20 | 10/20 |
| + log-inconsistent (19) | without (n = 89) | CDR-RO macro-F1 | 0.673 | 0.547 | 0.643 (0.056) [0.572, 0.638, 0.762] | 20/20 | 0/20 |
| + log-inconsistent (19) | without (n = 89) | F3 macro-F1 | 0.682 | 0.617 | 0.706 (0.032) [0.649, 0.705, 0.761] | 20/20 | 0/20 |
| + log-inconsistent (19) | without (n = 89) | R6 macro-F1 | 0.761 | 0.728 | 0.749 (0.019) [0.712, 0.749, 0.797] | 18/20 | 2/20 |
| + log-inconsistent (19) | without (n = 89) | R6 − CDR-RO, pp | 8.8 | 18.0 | 10.6 (5.7) [-1.5, 12.7, 18.0] | 0/20 | 20/20 |
| + log-inconsistent (19) | without (n = 89) | F3 − CDR-RO, pp | 0.9 | 7.0 | 6.3 (6.7) [-6.5, 6.0, 16.5] | 9/20 | 11/20 |
| + harvest signs (34) | all (n = 104) | CDR-RO macro-F1 | 0.692 | 0.439 | 0.672 (0.049) [0.589, 0.686, 0.759] | 20/20 | 0/20 |
| + harvest signs (34) | all (n = 104) | F3 macro-F1 | 0.692 | 0.640 | 0.713 (0.038) [0.643, 0.705, 0.768] | 20/20 | 0/20 |
| + harvest signs (34) | all (n = 104) | R6 macro-F1 | 0.759 | 0.740 | 0.755 (0.027) [0.700, 0.757, 0.797] | 15/20 | 6/20 |
| + harvest signs (34) | all (n = 104) | R6 − CDR-RO, pp | 6.8 | 30.2 | 8.4 (5.9) [-2.1, 6.7, 20.0] | 0/20 | 20/20 |
| + harvest signs (34) | all (n = 104) | F3 − CDR-RO, pp | 0.0 | 20.2 | 4.1 (5.3) [-2.9, 2.9, 17.4] | 0/20 | 20/20 |
| + harvest signs (34) | without (n = 89) | CDR-RO macro-F1 | 0.673 | 0.398 | 0.665 (0.047) [0.594, 0.674, 0.758] | 20/20 | 0/20 |
| + harvest signs (34) | without (n = 89) | F3 macro-F1 | 0.682 | 0.617 | 0.710 (0.046) [0.628, 0.703, 0.803] | 20/20 | 0/20 |
| + harvest signs (34) | without (n = 89) | R6 macro-F1 | 0.761 | 0.728 | 0.751 (0.027) [0.703, 0.747, 0.812] | 16/20 | 4/20 |
| + harvest signs (34) | without (n = 89) | R6 − CDR-RO, pp | 8.8 | 32.9 | 8.6 (5.8) [-2.5, 7.9, 21.2] | 0/20 | 20/20 |
| + harvest signs (34) | without (n = 89) | F3 − CDR-RO, pp | 0.9 | 21.9 | 4.5 (5.4) [-4.2, 4.4, 19.2] | 0/20 | 20/20 |

Reading. (i) With the unchanged training set the contrast is R6 − CDR-RO = 9.9 pp [-1.1, 20.2] against the registered CPU reference
and 6.8 pp [-3.8, 16.8] against the GPU refit of the same network; F3 − CDR-RO = 3.2 [-7.2, 13.3] and 0.0 [-9.2, 9.4].
Removing the sets from **scoring only** changes these contrasts by at most 2.1 pp and no interval excludes zero.
(ii) Removing the sets from **training** lowers every arm, but very unequally (scored on all 104 sessions): R6 0.759 → 0.740 / 0.740 / 0.740;
F3 0.692 → 0.682 / 0.640 / 0.640; CDR-RO 0.692 → 0.569 / 0.590 / 0.439. The retrained contrasts
R6 − CDR-RO = 19.2 [8.2, 30.0], 18.0 [4.5, 31.2] and 32.9 [20.5, 44.5] pp (trained without / scored without)
are therefore larger and their intervals exclude zero, **because the knock-CNN reference deteriorates, not because the anchored fusion improves**
(R6 itself is 1.9 pp lower at most). F3 − CDR-RO becomes 13.0 [2.3, 24.1], 7.0 [-3.8, 17.9] and 21.9 [9.8, 33.1] pp.
(iii) The reference is unstable under any refit: random removal of the same number of matched sessions moves CDR-RO over a range of
0.562–0.759 (SD about 0.05), R6 over 0.699–0.798 (SD about 0.02),
and R6 − CDR-RO from -2.1 to 23.5 pp (mean 8.8 pp). Against that reference distribution the questionable-set
CDR-RO is at or below 1, 0 and 0 of 20 draws, and the questionable-set R6 − CDR-RO is reached or exceeded by
2, 4 and 0 of 20 draws (scored on all; 2, 0, 0 scored without). Removing the questionable
sessions thus lowers the batch-held-out knock CNN at least as much as 19 or 20 of 20 matched random removals do; this analysis cannot say why,
and it is one fit per configuration with one seed.

## 6. Wording rule (plan, RA3), applied literally

- The abstract states the fusion result "under the primary label policy". (Unconditional in the plan.)
- "The retrained gain is called 'consistent across partitions' only if the corrected interval across the ten partitions excludes zero for at
  least two of the three sets": the corrected interval of the retrained cell excludes zero for **0 of 3 sets** (ten GPU partitions; also 0 of 3 with
  the CPU fit of p0). **The condition is not met: the retrained gain is to be described as dependent on the partition as well as on the label policy.**
  Suggested sentence: "Across the ten partitions, retraining without the questionable sessions gave a mean fusion-over-sound difference of
  2.7, 2.6 and 1.8 pp for the three exclusion sets (corrected resampled 95% intervals [-2.4, 7.8], [-1.9, 7.4]
  and [-3.5, 7.0], all including zero); the 4–5 pp gain of the primary partition was among the largest of the ten and depends
  on the partition as well as on the label policy."

## 7. Limitations

1. Post hoc and reviewer-requested; nothing here was registered before the data had been seen, and section 5 Table B2 and Table A3 were added
   after the planned results had been seen (DEVIATIONS.md).
2. One fit per configuration with one fixed seed (42). The control draws measure the effect of deleting data, not seed-to-seed variation;
   the batch-held-out knock CNN changed 16 of 104 gated predictions between CPU and GPU with identical data and seed, so its seed-level variation may
   be comparable to the deletion effects; it is not quantified here.
3. The knock CNN was refitted on GPU; the paper's primary-partition CNN is a CPU fit. For p0 the two platforms agree within 0.32 pp on the
   retrained gain; no CPU refit exists for partitions 1–9, the control draws or the batch-held-out retrained cells.
4. The corrected resampled interval is an approximation (it does not remove the dependence between overlapping training sets); the bootstrap
   intervals of single partitions and of the batch-held-out contrasts are conditional on the fitted predictions and ignore fitting variability.
   With 104 (89–95 after exclusion) endpoint sessions and three batches, the batch-held-out intervals are wide.
5. Scoring the removed sessions (cells "… / all") uses their common label, which is exactly what is in doubt for them.
6. Control draws are matched on harvest batch × common label only; they are drawn among all sessions not in the set being matched (so a draw
   for a smaller set can contain sessions of a stricter set). Controls for the ten-partition analysis were not run (plan: primary partition).
7. For F3/R6 the third set is indistinguishable from the second (see section 5). The R6 shift keeps using all registered intake sessions,
   16 of which belong to the third set (1 to the second, 0 to the first); an anchor-set sensitivity belongs to RA1, not to this analysis.
8. The label sets themselves are the v2.2 definitions; no new label information was obtained (the depositors were not queried).
