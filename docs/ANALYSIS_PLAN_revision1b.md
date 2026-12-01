# Analysis plan, revision 1b: Reviewer 5 (Digital, digital-4726002)

Status: written and committed **before** any of the analyses below were run; tagged locally as `prereg-revision1b`.
The tag is not public before the analyses run, and its commit date is set by the committer, so it gives no third-party
anchoring. All analyses here are **post hoc** with respect to the submitted article: they were designed after the labels of all
three batches, the submitted results and Reviewer 5's own reanalysis (which we reproduced before writing this plan: capture
date alone, one-hot logistic regression, macro-F1 0.789 over the ten partitions) had been seen. Their results are reported
whatever they are, beside the registered results, which stay unchanged.

Common settings unless stated: the 268 evaluation sessions (`audit/sessions.csv`, `in_evaluation_268`), the reconstructed
(common) label, the ten fruit partitions `fold_p0`-`fold_p9` (five folds each), session macro-F1 (primary) and accuracy
(secondary), the corrected resampled t interval over the ten partitions (as for H1-H3) and, for the primary partition, the
fruit-cluster bootstrap (2000 resamples). Inner model choice always uses fruit-grouped inner folds of the outer training data.
Random seed 42. Output: `results/revision1b/<analysis>/`, code `src/revision1b/`, optional run_all stage `REV1B=1`.

## B1. Metadata-only negative controls (R5 M1 i, m9, m11)

Features available without any sensor, per session:
- `date`: capture date, one-hot (dates of the training folds; an unseen date gets all zeros).
- `days`: `days_from_recorded_harvest`.
- `order`: intake versus later session (first session of the fruit in `audit/sessions.csv` versus any later one) and the
  session's rank among the fruit's sessions.

Models (nested; inner grid in brackets): M-date = L2 logistic regression on `date` (C in {0.01, 0.1, 1, 10, 100});
M-days = decision tree on `days` (max_depth in {1, 2, 3, 4}); M-order = logistic regression on `order` (C grid as above);
M-date+days = decision tree on `date`+`days` (max_depth in {2, 3, 4, 5}). Reported for the three-class task (ten partitions)
and, for the two-class task of Section 4.5, M-order (m11). Also reported: majority class and uniform random. These are
negative controls, not usable graders: they encode the capture schedule.

## B2. Does a sensor add information beyond acquisition timing? (R5 M1 ii)

For each single-sensor procedure (thermal, multispectral, sound, RGB; the nested-selected procedure of Table 4) and the two
designated fusions (thermal+sound+RGB mean rule, four-sensor stacking), on each of the ten partitions:
model T = logistic regression on the metadata features `date` + `days` + `order`; model T+S = the same plus the sensor's
session class probabilities (log-probabilities). To avoid leakage, the sensor probabilities used to fit the stacker on an outer
training fold are **inner out-of-fold** probabilities of the shipped nested pipeline where these exist; where only outer OOF
probabilities exist, the sensor model is refitted inside the outer training fold with fruit-grouped inner folds to produce them
(same candidate and hyperparameters as chosen for that outer fold). C is tuned in inner folds as in B1.
Contrast D_s = macro-F1(T+S) - macro-F1(T), corrected resampled 95% interval over ten partitions; primary-partition fruit-cluster
bootstrap interval as secondary.

Wording rule (fixed now): a sensor "adds information beyond acquisition timing" only if the interval of D_s lies entirely above
0; if it includes 0 we write "not shown to add information beyond acquisition timing"; we never write that a sensor carries no
ripeness information. If no sensor and no fusion meets the rule, the Abstract and Conclusions state that, in the three-class
task, no sensor was shown to add information beyond the acquisition timing that the protocol encodes.

Supporting analyses: (a) leave-one-capture-date-out for each sensor and for M-days (dates with a single class are scored but
reported separately); (b) a date probe: for each sensor's features, fruit-grouped prediction of intake-versus-later session
and of capture date, balanced accuracy against chance (analogue of the batch probe of Section 4.7).

## B3. Ripe versus Overripe on endpoint sessions (R5 M1 iv)

Population: the endpoint sessions of the evaluation set with label Ripe or Overripe. Validation: within-batch fruit-grouped
five-fold CV (folds taken from each partition, restricted to the batch), all ten partitions, scores pooled over the three batches
and per batch. Models: each single-sensor procedure (same candidate space as Table 4, two-class), the mean-rule fusion of
thermal+sound+RGB, and the metadata controls M-date and M-days. Contrast: each sensor minus M-days and minus M-date (macro-F1;
corrected resampled interval). Same wording rule as B2. This analysis is reported in the main text.

## B4. Elapsed-time reference under LOBO (R5 M5)

On the 104 endpoint sessions of rounds 4-7 (and the 109 of the reviewer's check, reported separately), batch-held-out:
models on `days` and on days since the fruit's intake session, decision tree (max_depth in {1, 2, 3, 4}) and logistic
regression (C grid), tuned by fruit-grouped inner CV within the two training batches. Report pooled and per-batch macro-F1
beside round 4's T1 (0.460) and the gated baseline (0.661), with the fruit-cluster bootstrap interval of the difference to the
gated baseline. The registered round-4 result is not changed.

## B5. Representation-matched sensor comparison (R5 M4)

(a) Same learner for all four sensors: standardized hand-crafted session features (thermal 67/70, multispectral 121/136,
sound recording features, RGB hand-crafted 100), each with L2 logistic regression (C grid) and with LightGBM (fixed grid of the
submitted candidate space), nested over the ten partitions, capture probabilities averaged to the session as in the paper.
(b) Frozen pretrained embeddings with a linear probe for every sensor for which shipped embeddings exist (RGB EfficientNet-B0,
MobileNetV2; round-5 embeddings where shipped). We report the ranking under (a) and (b) beside the pipeline ranking and
state the research question as a comparison of pipelines where the rankings differ.

## B6. Thermal and capture-count controls (R5 M4, M7, m7)

(a) Thermal: document from the deposit what is known (exported matrices, units, quantization, emissivity / reflected
temperature if recorded); refit the thermal procedure on features with session ambient temperature subtracted where an
ambient value is available, ten partitions. (b) Capture count: recompute session probabilities with k = 1 and k = 2 captures
per session (20 random draws each, from the shipped capture-level OOF probabilities; sessions with fewer captures keep all),
for all four sensors and the designated fusions.

## B7. Knock-CNN hardware and seeds (R5 M7)

(a) Report every ten-partition summary with the all-GPU manifest (GPU refit of partition 0, shipped as
`results/v19/p0_gpu_check`) beside the registered mixed manifest. (b) Seed variability: refit the knock CNN on all ten
partitions on the GPU host with seeds 1-4 (plus the shipped seed 42), report the seed SD of sound and of H1-H3 contrasts. The
registered values remain primary because they are the registered analysis, not because one platform is more accurate.

## Not planned

Contacting the depositors (R5 M2) is an author decision outside this plan. No multiplicity correction is planned across B1-B7;
all intervals are reported as unadjusted and exploratory.
