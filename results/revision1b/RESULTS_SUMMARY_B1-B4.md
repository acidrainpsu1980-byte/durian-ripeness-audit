# Revision 1b, analyses B1-B4 (Reviewer 5): results

Plan: `docs/ANALYSIS_PLAN_revision1b.md` (tag `prereg-revision1b`, commit 2b6e48a). All analyses are post hoc with respect to the submitted article. Departures and implementation choices: `DEVIATIONS.md`. Every number below is read from the CSV named in its section (`src/revision1b/write_summary.py`). Unless stated otherwise: 268 evaluation sessions, common label, ten fruit partitions (partition 0 with the registered CPU knock CNN), value = mean over 10 partitions x 5 folds of the fold-level session macro-F1 (the Table-4 estimate type), interval = corrected resampled t 95% interval; "p0 bootstrap" = fruit-cluster bootstrap (2000) of the pooled difference on the primary partition. Intervals are unadjusted and exploratory.

## Key outcomes

- **B1.** Sensor-free controls (ten-partition macro-F1 [95% CI]): capture date 0.787 [0.727, 0.847], days since harvest 0.759 [0.712, 0.807], date + days 0.807 [0.749, 0.865], date + days + order (T) 0.833 [0.770, 0.897]; majority class 0.248. Table-4 procedures: sound 0.803 [0.739, 0.867], thermal 0.738, RGB 0.701, multispectral 0.663, thermal+sound+RGB mean 0.821, four-sensor stacking 0.831. Two-class task: M-order 0.981 (primary-partition accuracy 0.982) vs sound 0.969 (primary-partition accuracy 0.983).
- **B2 (wording rule).** 0 of 6 procedures have a D_s interval above 0 (D_s from -1.6 to +3.2 pp; T alone 0.833). Outcome: "not shown to add information beyond acquisition timing" for every sensor and fusion, so the plan's Abstract/Conclusions statement applies: *in the three-class task, no sensor was shown to add information beyond the acquisition timing that the protocol encodes.*
- **B2 supporting.** Within capture dates (10 multi-class dates), T+RGB exceeded T by +14.0 pp (10/10 partitions; primary-partition bootstrap [5.5, 26.1]), a supporting signal outside the wording rule. Under leave-one-date-out, classical sound exceeded M-days on multi-class dates by +14.5 pp [2.1, 26.3] but not T. Date probe within Unripe sessions (chance 0.125): thermal 0.754, sound 0.846, multispectral 0.737, RGB embedding 0.627: every sensor's features encode the capture date (or the batch the date belongs to) beyond the class.
- **B3 (wording rule).** Ripe vs Overripe within batch (106 sessions): M-date 0.782 [0.719, 0.845], M-days 0.758 [0.688, 0.827]; best sensor procedure thermal+sound+RGB mean 0.749 [0.677, 0.822]; 0 of 14 sensor-minus-control intervals above 0, 3 entirely below 0. Outcome: no sensor or fusion was shown to add information beyond acquisition timing in Ripe vs Overripe.
- **B4.** On the 104 endpoint sessions under LOBO, a tuned tree on days since harvest scored 0.700 and a tuned tree on elapsed days 0.577, against T1 0.460 and the gated baseline 0.661; see the reconciliation paragraph.

## B1. Metadata-only negative controls (`b1_metadata/`)

Three-class task (`three_class_controls.csv`). Nested models, unweighted fits (balanced fits in the CSV).

| Model | Macro-F1, ten partitions [95% CI] | Range over partitions | Accuracy | Primary partition, fold-mean macro-F1 |
|---|---|---|---|---|
| M-date (capture date, LR) | 0.787 [0.727, 0.847] | 0.770-0.816 | 0.854 | 0.791 |
| M-days (days since harvest, tree) | 0.759 [0.712, 0.807] | 0.711-0.783 | 0.858 | 0.768 |
| M-order (intake flag + rank, LR) | 0.610 [0.532, 0.688] | 0.565-0.644 | 0.794 | 0.622 |
| M-date+days (tree) | 0.807 [0.749, 0.865] | 0.752-0.829 | 0.883 | 0.821 |
| T = date + days + order (LR; B2 reference) | 0.833 [0.770, 0.897] | 0.825-0.843 | 0.895 | 0.843 |
| Majority class | 0.248 [0.243, 0.254] | 0.248-0.248 | 0.594 | 0.248 |
| Uniform random (expectation) | 0.307 | - | 0.333 | 0.307 |
| R5 check, untuned: date LR (C = 1) | 0.787 [0.729, 0.846] | 0.770-0.811 | 0.854 | 0.789 |
| R5 check, untuned: days, depth-3 tree | 0.767 [0.708, 0.825] | 0.745-0.788 | 0.862 | 0.768 |
| R5 check, untuned: date+days, depth-4 tree | 0.821 [0.765, 0.877] | 0.798-0.836 | 0.890 | 0.827 |
| Sensor: thermal (nested family; Table 4) | 0.738 [0.666, 0.811] | 0.697-0.782 | 0.824 | 0.713 |
| Sensor: multispectral | 0.663 [0.599, 0.727] | 0.628-0.689 | 0.745 | 0.656 |
| Sensor: sound | 0.803 [0.739, 0.867] | 0.767-0.835 | 0.875 | 0.828 |
| Sensor: RGB | 0.701 [0.630, 0.772] | 0.644-0.743 | 0.779 | 0.712 |
| Fusion: thermal+sound+RGB mean | 0.821 [0.777, 0.864] | 0.796-0.845 | 0.889 | 0.845 |
| Fusion: four-sensor stacking | 0.831 [0.772, 0.889] | 0.793-0.871 | 0.894 | 0.845 |

Table-4 procedure minus metadata control, three-class macro-F1 in pp [corrected resampled 95% CI] (`procedure_minus_control.csv`):

| Procedure | minus M-date | minus M-days | minus M-date+days | minus T |
|---|---|---|---|---|
| thermal (nested family) | -4.9 [-12.0, 2.3] | -2.1 [-10.4, 6.3] | -6.8 [-15.3, 1.6] | -9.5 [-17.8, -1.2] |
| multispectral (nested family) | -12.4 [-20.1, -4.7] | -9.6 [-16.8, -2.4] | -14.4 [-22.4, -6.4] | -17.0 [-25.5, -8.5] |
| sound (nested family) | +1.6 [-3.6, 6.7] | +4.3 [-4.3, 12.9] | -0.4 [-7.0, 6.2] | -3.1 [-10.2, 4.1] |
| RGB (nested family) | -8.6 [-18.0, 0.8] | -5.8 [-14.1, 2.4] | -10.6 [-19.1, -2.1] | -13.2 [-22.7, -3.8] |
| thermal+sound+RGB mean (nested families) | +3.4 [-1.3, 8.0] | +6.1 [-0.1, 12.4] | +1.4 [-4.7, 7.4] | -1.3 [-7.5, 5.0] |
| four-sensor stacking (nested families) | +4.4 [-1.8, 10.5] | +7.1 [-0.3, 14.6] | +2.4 [-4.2, 8.9] | -0.3 [-7.2, 6.6] |

Two-class task of Section 4.5, Unripe vs Ripe+Overripe (m11; `two_class_controls.csv`):

| Model | Primary partition, fold-mean accuracy | Ten partitions, macro-F1 [95% CI] | Ten partitions, accuracy |
|---|---|---|---|
| M-order (nested LR on intake flag + rank) | 0.982 | 0.981 [0.962, 0.999] | 0.981 |
| Rule: a later session is not Unripe (no fitting) | 0.982 | 0.981 [0.962, 0.999] | 0.981 |
| M-days | 0.974 | 0.972 [0.953, 0.992] | 0.974 |
| Sensor: sound (nested family) | 0.983 | 0.969 [0.937, 1.002] | 0.970 |
| Fusion: thermal+sound+RGB mean | 0.980 | 0.986 [0.968, 1.004] | 0.986 |
| Fusion: four-sensor stacking | 0.983 | 0.983 [0.960, 1.006] | 0.983 |

Sound minus M-order, two-class macro-F1: -1.1 pp [-5.2, 3.0]. The submitted two-class sound accuracy (0.983) is the primary-partition fold-mean of the development pipeline (`results/two_class_results.csv`).

## B2. Does a sensor add information beyond acquisition timing? (`b2_beyond_timing/`, `b2_lodo/`, `b2_date_probe/`)

Nested T (date + days + order) vs T+S (T plus the procedure's session log-probabilities; inner out-of-fold probabilities from the shipped fold-pair fits, no model retrained; stacking: see DEVIATIONS item 12). D_s = macro-F1(T+S) - macro-F1(T).

T alone: 0.833 [0.770, 0.897] (accuracy 0.895).

| Procedure S | S alone | T+S | D_s, pp [95% CI] | Partitions with D_s > 0 | p0 bootstrap, pp | Wording rule |
|---|---|---|---|---|---|---|
| thermal | 0.738 | 0.817 | -1.6 [-7.5, 4.3] | 2/10 | +0.4 [-4.2, 4.9] | not shown to add information beyond acquisition timing |
| multispectral | 0.663 | 0.838 | +0.4 [-4.8, 5.7] | 6/10 | -1.1 [-5.4, 3.1] | not shown to add information beyond acquisition timing |
| sound | 0.803 | 0.839 | +0.6 [-4.9, 6.1] | 4/10 | -1.4 [-4.8, 1.9] | not shown to add information beyond acquisition timing |
| rgb | 0.701 | 0.860 | +2.6 [-3.4, 8.7] | 9/10 | +4.1 [-1.9, 9.7] | not shown to add information beyond acquisition timing |
| thermal+sound+rgb\|mean | 0.821 | 0.866 | +3.2 [-3.4, 9.8] | 10/10 | +1.5 [-3.8, 6.4] | not shown to add information beyond acquisition timing |
| thermal+multispectral+sound+rgb\|stacking | 0.831 | 0.851 | +1.7 [-4.9, 8.3] | 7/10 | +2.0 [-2.2, 6.4] | not shown to add information beyond acquisition timing |

Balanced fits: D_s ranges from -1.7 to +2.3 pp; every interval includes 0 (lower bounds -8.1 to -4.1).

**Wording rule (B2): 0 of 6 procedures meet it.** In the three-class task, no sensor and no fusion was shown to add information beyond the acquisition timing that the protocol encodes (the Abstract/Conclusions statement required by the plan applies). We do not write that any sensor carries no ripeness information.

(a) Leave-one-capture-date-out, fruit-grouped (`lodo_scores.csv`, `lodo_contrasts.csv`; 18 dates; sound = classical LR, DEVIATIONS item 13):

| Model | Pooled macro-F1 [fruit bootstrap 95% CI] | Accuracy | Multi-class dates (n = 138): macro-F1 | Single-class dates (n = 130): accuracy |
|---|---|---|---|---|
| thermal (svm_rbf) | 0.426 [0.360, 0.491] | 0.575 | 0.338 | 0.746 |
| multispectral (logreg) | 0.558 [0.495, 0.620] | 0.631 | 0.484 | 0.792 |
| sound (logreg) | 0.664 [0.604, 0.718] | 0.743 | 0.621 | 0.862 |
| rgb (efficientnetb0_probe) | 0.580 [0.514, 0.641] | 0.690 | 0.444 | 0.954 |
| M-days | 0.613 [0.545, 0.676] | 0.713 | 0.476 | 0.977 |
| M-order | 0.545 [0.486, 0.602] | 0.724 | 0.576 | 0.869 |
| T | 0.652 [0.587, 0.712] | 0.802 | 0.619 | 0.977 |

Sensor minus M-days / minus T under LODO, pooled macro-F1 in pp [fruit bootstrap 95% CI]:

| Sensor | minus M-days, all dates | minus M-days, multi-class dates | minus T, all dates | minus T, multi-class dates |
|---|---|---|---|---|
| thermal (svm_rbf) | -18.7 [-27.1, -10.9] | -13.8 [-24.5, -3.5] | -22.5 [-31.7, -13.4] | -28.2 [-39.1, -17.3] |
| multispectral (logreg) | -5.5 [-13.4, 2.5] | +0.8 [-9.9, 12.1] | -9.4 [-17.1, -1.6] | -13.5 [-23.1, -3.7] |
| sound (logreg) | +5.1 [-3.3, 14.0] | +14.5 [2.1, 26.3] | +1.2 [-6.3, 9.1] | +0.2 [-8.7, 8.7] |
| rgb (efficientnetb0_probe) | -3.3 [-11.7, 4.9] | -3.2 [-13.9, 8.1] | -7.2 [-15.7, 1.0] | -17.5 [-27.5, -7.8] |

Within-date stratified evaluation of the shipped ten-partition predictions (supporting; `within_date_stratified.csv`, `within_date_contrasts.csv`): session-weighted macro-F1 within the 10 multi-class dates (138 sessions); M-date is constant within a date (0.389). T 0.592; M-days 0.534.

| Contrast | Ten-partition mean difference, pp | Partitions favouring candidate | p0 difference [fruit bootstrap 95% CI], pp |
|---|---|---|---|
| T+thermal minus T | +1.1 | 4/10 | +6.0 [-1.5, 14.1] |
| T+multispectral minus T | +7.0 | 9/10 | +1.9 [-3.9, 7.2] |
| T+sound minus T | +4.8 | 7/10 | -0.4 [-3.8, 2.3] |
| T+rgb minus T | +14.0 | 10/10 | +19.5 [5.5, 26.1] |
| T+thermal+sound+rgb\|mean minus T | +12.3 | 10/10 | +12.6 [-2.0, 19.1] |
| T+thermal+multispectral+sound+rgb\|stacking minus T | +9.5 | 9/10 | +14.5 [0.3, 19.9] |
| S only: thermal minus M-days | -4.5 | 1/10 | -4.4 [-17.3, 3.5] |
| S only: thermal minus T | -10.2 | 1/10 | -9.3 [-22.4, -1.3] |
| S only: multispectral minus M-days | +1.9 | 7/10 | +0.7 [-13.4, 11.2] |
| S only: multispectral minus T | -3.9 | 2/10 | -4.3 [-19.1, 6.7] |
| S only: sound minus M-days | +2.4 | 6/10 | +4.5 [-1.5, 11.9] |
| S only: sound minus T | -3.4 | 1/10 | -0.4 [-6.7, 6.0] |
| S only: rgb minus M-days | +2.8 | 8/10 | +3.5 [-10.9, 14.4] |
| S only: rgb minus T | -3.0 | 3/10 | -1.4 [-16.7, 9.5] |
| S only: thermal+sound+rgb\|mean minus M-days | +5.1 | 10/10 | +9.0 [-0.7, 17.4] |
| S only: thermal+sound+rgb\|mean minus T | -0.6 | 5/10 | +4.1 [-5.9, 12.2] |
| S only: thermal+multispectral+sound+rgb\|stacking minus M-days | +12.2 | 10/10 | +9.7 [1.9, 18.8] |
| S only: thermal+multispectral+sound+rgb\|stacking minus T | +6.4 | 10/10 | +4.7 [-2.4, 12.7] |

(b) Date probe (`date_probe.csv`): pooled balanced accuracy, mean over the ten partitions (range); chance = 1/number of classes.

| Features | intake vs later (chance 0.500) | capture date (chance 0.056) | capture date \| Unripe (chance 0.125) | capture date \| Ripe or Overripe (chance 0.071) |
|---|---|---|---|---|
| thermal:full | 0.871 (0.846-0.894) | 0.768 (0.748-0.786) | 0.754 (0.686-0.840) | 0.684 (0.617-0.719) |
| multispectral:full | 0.849 (0.835-0.872) | 0.648 (0.608-0.687) | 0.737 (0.621-0.804) | 0.533 (0.498-0.563) |
| sound:full | 0.934 (0.922-0.945) | 0.762 (0.726-0.802) | 0.846 (0.799-0.900) | 0.608 (0.576-0.644) |
| rgb:hc | 0.841 (0.823-0.863) | 0.479 (0.445-0.513) | 0.612 (0.563-0.639) | 0.409 (0.372-0.456) |
| rgb:effnet | 0.870 (0.849-0.883) | 0.486 (0.458-0.506) | 0.627 (0.587-0.660) | 0.370 (0.331-0.401) |
| label only | 0.985 (0.985-0.985) | 0.129 (0.091-0.175) | - | - |

## B3. Ripe vs Overripe on the endpoint sessions, within-batch fruit-grouped CV (`b3_ripe_overripe/`)

106 endpoint Ripe/Overripe sessions (Immature 34 (11 Overripe), Mature 41 (20 Overripe), Overmature 31 (18 Overripe)); macro-F1 over Ripe/Overripe; fold k pooled over the three batches. Knock CNN from the shipped three-class fits (DEVIATIONS item 17).

| Model | Macro-F1, ten partitions [95% CI] | Accuracy | Immature | Mature | Overmature |
|---|---|---|---|---|---|
| thermal (nested family) | 0.698 [0.612, 0.784] | 0.707 | 0.400 | 0.829 | 0.737 |
| multispectral (nested family) | 0.726 [0.646, 0.805] | 0.731 | 0.520 | 0.809 | 0.755 |
| sound (nested family) | 0.708 [0.625, 0.790] | 0.715 | 0.497 | 0.829 | 0.661 |
| rgb (nested family) | 0.724 [0.628, 0.821] | 0.729 | 0.612 | 0.802 | 0.709 |
| sound (classical families only) | 0.680 [0.605, 0.756] | 0.686 | 0.437 | 0.883 | 0.542 |
| sound (knock CNN only, three-class fits) | 0.742 [0.652, 0.832] | 0.749 | 0.530 | 0.817 | 0.768 |
| thermal+sound+RGB mean (nested families) | 0.749 [0.677, 0.822] | 0.754 | 0.481 | 0.885 | 0.745 |
| M-date | 0.782 [0.719, 0.845] | 0.786 | 0.420 | 0.902 | 0.808 |
| M-days | 0.758 [0.688, 0.827] | 0.765 | 0.408 | 0.878 | 0.796 |
| M-date, all 109 Ripe/Overripe sessions (sensitivity) | 0.742 [0.680, 0.805] | 0.749 | - | - | - |
| M-days, all 109 Ripe/Overripe sessions (sensitivity) | 0.765 [0.697, 0.834] | 0.775 | - | - | - |

Per-batch columns: macro-F1 pooled within the batch, mean over the ten partitions (`per_batch.csv`).

| Procedure | minus M-days, pp [95% CI] | minus M-date, pp [95% CI] | Wording rule |
|---|---|---|---|
| thermal (nested family) | -5.9 [-15.5, 3.6] | -8.4 [-16.2, -0.6] | not shown to add information beyond acquisition timing |
| multispectral (nested family) | -3.2 [-11.1, 4.7] | -5.7 [-13.9, 2.5] | not shown to add information beyond acquisition timing |
| sound (nested family) | -5.0 [-12.1, 2.2] | -7.4 [-14.7, -0.2] | not shown to add information beyond acquisition timing |
| rgb (nested family) | -3.4 [-14.9, 8.2] | -5.8 [-17.3, 5.7] | not shown to add information beyond acquisition timing |
| sound (classical families only) | -7.7 [-16.8, 1.3] | -10.2 [-19.1, -1.4] | not shown to add information beyond acquisition timing |
| sound (knock CNN only, three-class fits) | -1.6 [-8.2, 5.0] | -4.1 [-11.1, 3.0] | not shown to add information beyond acquisition timing |
| thermal+sound+RGB mean (nested families) | -0.8 [-6.9, 5.3] | -3.3 [-9.8, 3.3] | not shown to add information beyond acquisition timing |

**Wording rule (B3): 0 of 14 contrasts have an interval above 0**; no sensor procedure and not the mean-rule fusion was shown to add information beyond the metadata controls in Ripe vs Overripe. Intervals entirely below 0: thermal (nested family) minus M-date (-8.4 pp), sound (nested family) minus M-date (-7.4 pp), sound (classical families only) minus M-date (-10.2 pp).

## B4. Tuned elapsed-time reference under LOBO (`b4_elapsed/`)

Macro-F1 over Ripe/Overripe, gated; batch held out; inner fruit-grouped CV within the two training batches. Difference to the gated baseline CDR-RO with the fruit-cluster bootstrap 95% interval.

Population 104 (rounds 4-7):

| Model | Pooled | Immature | Mature | Overmature | minus CDR-RO, pp [95% CI] |
|---|---|---|---|---|---|
| CDR-RO (gated baseline) | 0.661 | 0.558 | 0.829 | 0.370 | - |
| T1 (round 4, shipped) | 0.460 | 0.244 | 0.441 | 0.487 | -20.1 [-33.8, -6.2] |
| days \| tuned | 0.700 | 0.589 | 0.707 | 0.793 | +4.0 [-9.9, 17.2] |
| days \| tree | 0.700 | 0.589 | 0.707 | 0.793 | +4.0 [-9.9, 17.2] |
| days \| LR | 0.460 | 0.244 | 0.441 | 0.487 | -20.1 [-33.8, -6.2] |
| elapsed \| tuned | 0.577 | 0.244 | 0.752 | 0.604 | -8.4 [-21.3, 4.2] |
| elapsed \| tree | 0.577 | 0.244 | 0.752 | 0.604 | -8.4 [-21.3, 4.2] |
| elapsed \| LR | 0.396 | 0.244 | 0.339 | 0.293 | -26.4 [-40.1, -13.2] |
| days \| R5 depth-2 tree (untuned) | 0.429 | 0.244 | 0.286 | 0.793 | -23.2 [-38.4, -8.0] |
| elapsed \| R5 depth-2 tree (untuned) | 0.558 | 0.244 | 0.699 | 0.604 | -10.3 [-23.3, 1.6] |
| days \| tuned [balanced] | 0.700 | 0.589 | 0.707 | 0.793 | +4.0 [-9.8, 16.8] |
| elapsed \| tuned [balanced] | 0.577 | 0.244 | 0.752 | 0.604 | -8.4 [-21.3, 4.2] |

Population 109 (Reviewer 5: all Ripe/Overripe):

| Model | Pooled | Immature | Mature | Overmature | minus CDR-RO, pp [95% CI] |
|---|---|---|---|---|---|
| CDR-RO (gated baseline) | 0.638 | 0.558 | 0.829 | 0.346 | - |
| days \| tuned | 0.712 | 0.589 | 0.707 | 0.823 | +7.4 [-5.3, 20.2] |
| days \| tree | 0.712 | 0.589 | 0.707 | 0.823 | +7.4 [-5.3, 20.2] |
| days \| LR | 0.470 | 0.244 | 0.441 | 0.507 | -16.8 [-29.0, -3.2] |
| elapsed \| tuned | 0.567 | 0.244 | 0.699 | 0.614 | -7.0 [-19.7, 5.0] |
| elapsed \| tree | 0.567 | 0.244 | 0.699 | 0.614 | -7.0 [-19.7, 5.0] |
| elapsed \| LR | 0.407 | 0.244 | 0.339 | 0.320 | -23.1 [-35.3, -9.8] |
| days \| R5 depth-2 tree (untuned) | 0.690 | 0.589 | 0.641 | 0.823 | +5.2 [-7.1, 17.5] |
| elapsed \| R5 depth-2 tree (untuned) | 0.407 | 0.244 | 0.248 | 0.614 | -23.1 [-37.6, -8.4] |
| days \| tuned [balanced] | 0.712 | 0.589 | 0.707 | 0.823 | +7.4 [-5.3, 20.1] |
| elapsed \| tuned [balanced] | 0.615 | 0.244 | 0.829 | 0.614 | -2.3 [-14.3, 9.6] |

Learners chosen by the inner CV for 'days | tuned' on the 104 sessions (held-out batch: choice): Immature: tree {'max_depth': 1}; Mature: tree {'max_depth': 1}; Overmature: tree {'max_depth': 4} (`chosen.csv`).

Reconciliation with Reviewer 5 (M5). The reviewer's values quoted here come from the reviewer's report, not from our files: depth-2 tree on days since harvest, 109 sessions, pooled about 0.61 (Immature 0.24, Mature 0.64, Overmature 0.82). Our untuned reproduction gives pooled 0.690 (Immature 0.589, Mature 0.641, Overmature 0.823): Mature and Overmature agree, Immature does not (the reviewer's code is not available). On the 104 sessions, round 4's T1 (elapsed days since intake, logistic regression on recordings) scored 0.460; a tuned tree on elapsed days scored 0.577 and a tuned tree on days since harvest 0.700, against 0.661 for the gated baseline. T1 therefore understated the elapsed-time reference: a monotone logistic model on one time feature cannot represent batch-specific timing thresholds, and a tuned tree on days since harvest was not shown to differ from the gated baseline (its interval above includes 0). The registered round-4 result is unchanged.

