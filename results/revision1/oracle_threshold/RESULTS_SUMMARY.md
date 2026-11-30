# RA2 — empirical optimal batch-specific thresholds (revision 1, Reviewer 4 comment 2)

Post hoc sensitivity analysis under `docs/ANALYSIS_PLAN_revision1.md` (RA2). The thresholds are chosen with the labels of the held-out batches; the quantity is **the empirical optimum of batch-specific thresholds, conditional on these scores and labels**. It is a diagnostic, not a method and not an upper bound.

## What was run

- Population: the 104 round-4 endpoint sessions (103 fruits; 34 / 41 / 29 sessions in the Immature / Mature / Overmature batch), leave-one-batch-out scores of every arm as shipped in v2.3.2 (nothing was refitted).
- `src/foundation/posthoc_oracle_headroom.py` (shipped, unchanged) was rerun into `shipped_rerun/`: both tables are byte-identical to `results/round7/posthoc_oracle_headroom*.csv` (`src/audit/compare_tables.py`: 2/2 identical, max |diff| = 0).
- `src/revision1/oracle_thresholds.py`: candidates per batch = every unique score (Overripe if score ≥ t) plus t = +∞ (all Ripe); the smallest score gives all Overripe. (a) *batchwise* optimum: each batch's macro-F1 maximized separately, predictions pooled; (b) *joint* optimum: exhaustive search over the product of the three candidate sets (44,100 triples for a tie-free arm) for the maximum of the pooled macro-F1; ties to the first triple in the order Immature, Mature, Overmature with thresholds ascending.
- Fruit-cluster bootstrap as `evaluate.paired` (2,000 resamples, seed 42, the same resampling weights; checked by reproducing its fixed-threshold intervals to 1e-9). Thresholds are re-optimized in every resample for every optimized arm (candidates: the scores present in the resample, plus +∞). Arms *as used* keep their shipped predictions.
- Checks (all passed, `verification.json`): the vectorized joint search equals an explicit triple loop for all 32 arms on the original sample (value and thresholds); equals a loop scoring every triple's prediction vector with `sklearn.metrics.f1_score` for F3, CDR-RO, R6; equals a loop on the materialized resample for the first 25 resamples of F3 and CDR-RO (optimum, thresholds and their score on the original sample); the v2.3.0 pooled values are recomputed to 1e-9 for the 13 shipped arms.
- Arms: 30 in the plan's list (CDR-RO, K1, the 21 round-5 single-encoder probes, A1ft, F1, F3, R6, R7, R7-nc, R7-ce) and 2 further arms of the v2.3.0 table (R7-A, R7-noRGB; not in the plan's list, marked †).

## Result 1 — joint versus batchwise optimum

- The all-Ripe boundary changes **no** batchwise optimum: for all 32 arms the batchwise value with the boundary equals the v2.3.0 value (max |diff| = 0); no batchwise optimum sits on a constant-class boundary (0 of 96 arm-by-batch cells).
- The joint optimum exceeds the batchwise one for 25 of 32 arms (median gap 0.47 pp, maximum 9.45 pp, V-thermal_mm-DINO). At the joint optimum 6 arm-by-batch cells are all Overripe and 2 all Ripe.
- **F3**: batchwise 0.7979, joint 0.7981 (+0.01 pp; 4 sessions change, 1 batch threshold differs). **CDR-RO**: batchwise 0.7167, joint 0.7404 (+2.36 pp; 30 sessions change).
- A joint optimum can raise the pooled score while lowering the batch scores: for CDR-RO the Overmature batch goes to all Overripe (batch macro-F1 0.543 → 0.370) and the Immature threshold rises (fraction predicted Overripe 0.35 → 0.09; batch macro-F1 0.704 → 0.640). Such a gain comes from the different class proportions of the batches (Overripe 0.32 / 0.49 / 0.59), not from the arm's ranking within a batch.
- R6 and F3 have the same optima (verified, not assumed): same within-batch order = True, same optimal predictions (joint and batchwise) = True, max |diff| of the apparent values 0, of all bootstrap quantities 0.

Pooled macro-F1 (Ripe, Overripe). *Optimism* = mean over resamples of (score of the resample-optimal thresholds on the resample − their score on the original sample); *corrected* = apparent − optimism; intervals = 95% percentile intervals of the re-optimized statistic.

| Arm | As used | Batchwise, v2.3.0 | Batchwise, both boundaries | Joint | Joint − batchwise (pp) | Sessions changed | Joint optimism (pp) | Joint corrected | Joint 95% CI | Batchwise optimism (pp) | Batchwise corrected | Batchwise 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CDR-RO | 0.661 | 0.717 | 0.717 | 0.740 | +2.36 | 30 | 5.9 | 0.681 | [0.701, 0.845] | 5.4 | 0.662 | [0.666, 0.834] |
| K1 | 0.567 | 0.729 | 0.729 | 0.750 | +2.07 | 25 | 5.3 | 0.697 | [0.696, 0.846] | 4.8 | 0.681 | [0.667, 0.835] |
| A1 | 0.649 | 0.788 | 0.788 | 0.788 | +0.00 | 0 | 5.6 | 0.732 | [0.745, 0.879] | 5.4 | 0.735 | [0.724, 0.875] |
| A1b | 0.560 | 0.663 | 0.663 | 0.672 | +0.86 | 16 | 7.0 | 0.602 | [0.640, 0.792] | 5.6 | 0.607 | [0.607, 0.777] |
| A1c | 0.656 | 0.759 | 0.759 | 0.759 | +0.00 | 0 | 5.0 | 0.709 | [0.704, 0.854] | 4.9 | 0.710 | [0.692, 0.853] |
| A1p | 0.637 | 0.759 | 0.759 | 0.764 | +0.51 | 9 | 5.5 | 0.709 | [0.718, 0.861] | 5.2 | 0.706 | [0.699, 0.856] |
| A1s | 0.552 | 0.561 | 0.561 | 0.615 | +5.46 | 36 | 7.0 | 0.545 | [0.577, 0.730] | 6.3 | 0.498 | [0.531, 0.713] |
| A1w | 0.663 | 0.730 | 0.730 | 0.760 | +2.97 | 29 | 5.7 | 0.703 | [0.722, 0.857] | 5.2 | 0.678 | [0.696, 0.852] |
| A2 | 0.606 | 0.702 | 0.702 | 0.721 | +1.92 | 14 | 5.4 | 0.667 | [0.665, 0.823] | 5.3 | 0.649 | [0.636, 0.813] |
| A3 | 0.569 | 0.804 | 0.804 | 0.806 | +0.18 | 4 | 4.6 | 0.760 | [0.755, 0.892] | 4.5 | 0.759 | [0.740, 0.891] |
| A4 | 0.541 | 0.728 | 0.728 | 0.740 | +1.19 | 7 | 6.0 | 0.680 | [0.691, 0.840] | 5.3 | 0.675 | [0.675, 0.837] |
| A5 | 0.739 | 0.805 | 0.805 | 0.805 | +0.00 | 0 | 5.6 | 0.750 | [0.766, 0.894] | 4.7 | 0.758 | [0.756, 0.894] |
| A6 | 0.702 | 0.771 | 0.771 | 0.771 | +0.00 | 0 | 5.3 | 0.718 | [0.721, 0.865] | 5.0 | 0.722 | [0.696, 0.862] |
| V-ms-CLIP | 0.407 | 0.643 | 0.643 | 0.678 | +3.45 | 17 | 6.3 | 0.614 | [0.634, 0.786] | 6.0 | 0.583 | [0.601, 0.774] |
| V-ms-DINO | 0.640 | 0.785 | 0.785 | 0.786 | +0.19 | 4 | 4.6 | 0.740 | [0.730, 0.874] | 4.5 | 0.739 | [0.722, 0.873] |
| V-ms-SIGLIP | 0.533 | 0.710 | 0.710 | 0.711 | +0.16 | 6 | 6.6 | 0.646 | [0.673, 0.816] | 6.2 | 0.648 | [0.650, 0.808] |
| V-rgb-CLIP | 0.600 | 0.719 | 0.719 | 0.719 | +0.00 | 0 | 5.8 | 0.661 | [0.666, 0.817] | 4.1 | 0.678 | [0.652, 0.816] |
| V-rgb-DINO | 0.625 | 0.694 | 0.694 | 0.721 | +2.74 | 18 | 5.1 | 0.670 | [0.662, 0.816] | 4.8 | 0.645 | [0.641, 0.811] |
| V-rgb-SIGLIP | 0.625 | 0.702 | 0.702 | 0.702 | +0.00 | 0 | 6.0 | 0.642 | [0.660, 0.808] | 4.4 | 0.658 | [0.639, 0.807] |
| V-thermal-CLIP | 0.374 | 0.612 | 0.612 | 0.625 | +1.29 | 27 | 8.2 | 0.542 | [0.612, 0.753] | 6.0 | 0.552 | [0.577, 0.743] |
| V-thermal-DINO | 0.489 | 0.670 | 0.670 | 0.679 | +0.91 | 5 | 5.8 | 0.621 | [0.629, 0.786] | 5.9 | 0.611 | [0.596, 0.779] |
| V-thermal-SIGLIP | 0.357 | 0.528 | 0.528 | 0.604 | +7.58 | 29 | 6.6 | 0.538 | [0.559, 0.711] | 7.3 | 0.455 | [0.489, 0.689] |
| V-thermal_mm-DINO | 0.399 | 0.549 | 0.549 | 0.643 | +9.45 | 19 | 5.8 | 0.585 | [0.588, 0.744] | 7.6 | 0.473 | [0.511, 0.728] |
| A1ft | 0.730 | 0.797 | 0.797 | 0.797 | +0.00 | 0 | 4.4 | 0.753 | [0.743, 0.885] | 4.5 | 0.752 | [0.727, 0.883] |
| F1 | 0.731 | 0.786 | 0.786 | 0.788 | +0.13 | 4 | 5.2 | 0.736 | [0.746, 0.886] | 4.7 | 0.739 | [0.734, 0.884] |
| F3 | 0.692 | 0.798 | 0.798 | 0.798 | +0.01 | 4 | 5.1 | 0.747 | [0.758, 0.893] | 5.1 | 0.747 | [0.752, 0.892] |
| R6 | 0.759 | 0.798 | 0.798 | 0.798 | +0.01 | 4 | 5.1 | 0.747 | [0.758, 0.893] | 5.1 | 0.747 | [0.752, 0.892] |
| R7 | 0.670 | 0.737 | 0.737 | 0.740 | +0.23 | 6 | 5.6 | 0.684 | [0.694, 0.837] | 4.5 | 0.693 | [0.680, 0.834] |
| R7-nc | 0.644 | 0.717 | 0.717 | 0.721 | +0.42 | 10 | 6.3 | 0.658 | [0.679, 0.828] | 5.0 | 0.667 | [0.668, 0.828] |
| R7-ce | 0.750 | 0.798 | 0.798 | 0.798 | +0.01 | 2 | 5.3 | 0.746 | [0.755, 0.884] | 5.1 | 0.746 | [0.744, 0.884] |
| R7-A † | 0.569 | 0.682 | 0.682 | 0.721 | +3.87 | 36 | 6.6 | 0.655 | [0.689, 0.821] | 6.5 | 0.617 | [0.647, 0.813] |
| R7-noRGB † | 0.583 | 0.673 | 0.673 | 0.685 | +1.19 | 14 | 7.0 | 0.615 | [0.654, 0.797] | 6.0 | 0.613 | [0.628, 0.786] |

Thresholds of the two arms of the contrasts (score = P(Overripe | Ripe or Overripe); R6 as F3):

| Arm | Batch | n | Candidates | Threshold, batchwise | Threshold, joint | Fraction Overripe, batchwise | Fraction Overripe, joint | Batch macro-F1, batchwise | Batch macro-F1, joint | Boundary at joint optimum | Sessions changed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CDR-RO | Immature | 34 | 35 | 0.6058 | 0.7075 | 0.35 | 0.09 | 0.704 | 0.640 | none | 9 |
| CDR-RO | Mature | 41 | 42 | 0.5041 | 0.5041 | 0.56 | 0.56 | 0.829 | 0.829 | none | 0 |
| CDR-RO | Overmature | 29 | 30 | 0.9562 | 0.5493 | 0.28 | 1.00 | 0.543 | 0.370 | all Overripe | 21 |
| F3 | Immature | 34 | 35 | 0.7244 | 0.7244 | 0.26 | 0.26 | 0.717 | 0.717 | none | 0 |
| F3 | Mature | 41 | 42 | 0.2438 | 0.1607 | 0.56 | 0.66 | 0.780 | 0.776 | none | 4 |
| F3 | Overmature | 29 | 30 | 0.8755 | 0.8755 | 0.72 | 0.72 | 0.847 | 0.847 | none | 0 |

## Result 2 — contrasts with re-optimization in every resample

Differences in pooled macro-F1, percentage points. *Re-optimized 95% CI*: percentile interval, thresholds re-optimized in every resample. *Corrected*: difference of the optimism-corrected values (an arm as used has no optimism). *Fixed-threshold CI*: the optimal predictions held fixed (the v2.3.0 treatment; for comparison only). *v2.3.0*: the shipped row (batchwise optimum without the all-Ripe boundary, thresholds fixed).

**The three contrasts of the plan (joint optimum):**

| Contrast | Apparent | Re-optimized 95% CI | Bootstrap mean | Optimism, candidate | Optimism, reference | Corrected | Fixed-threshold 95% CI | v2.3.0 (fixed) |
|---|---|---|---|---|---|---|---|---|
| F3 joint optimum − CDR-RO as used | +13.8 | [6.0, 27.0] | +16.7 | 5.1 | 0.0 | +8.7 | [2.7, 24.3] | +13.7 [3.2, 24.2] |
| F3 joint optimum − R6 as used | +3.9 | [2.0, 12.6] | +6.8 | 5.1 | 0.0 | −1.2 | [−1.9, 9.8] | +3.8 [−0.04, 8.7] |
| F3 joint optimum − CDR-RO joint optimum | +5.8 | [−3.2, 13.5] | +5.3 | 5.1 | 5.9 | +6.6 | [−4.0, 16.2] | +8.1 [−2.7, 19.1] |

**The same contrasts with the batchwise optimum, and the other rows of the v2.3.0 table (not in the plan; for continuity):**

| Contrast | Apparent | Re-optimized 95% CI | Bootstrap mean | Optimism, candidate | Optimism, reference | Corrected | Fixed-threshold 95% CI | v2.3.0 (fixed) |
|---|---|---|---|---|---|---|---|---|
| R7 joint optimum − CDR-RO as used | +7.9 | [−0.4, 21.1] | +10.7 | 5.6 | 0.0 | +2.3 | [−3.3, 18.2] | +7.7 [−4.6, 18.6] |
| R7 joint optimum − CDR-RO joint optimum | −0.1 | [−9.6, 7.8] | −0.7 | 5.6 | 5.9 | +0.3 | [−10.9, 10.6] | +2.1 [−8.9, 12.5] |
| F1 joint optimum − CDR-RO joint optimum | +4.7 | [−3.9, 12.4] | +4.3 | 5.2 | 5.9 | +5.5 | [−6.0, 15.2] | +7.0 [−4.1, 18.8] |
| A5 joint optimum − CDR-RO joint optimum | +6.5 | [−1.1, 13.4] | +5.9 | 5.6 | 5.9 | +6.8 | [−4.7, 18.1] | +8.8 [0.1, 18.0] |
| K1 joint optimum − CDR-RO joint optimum | +1.0 | [−5.4, 5.0] | −0.1 | 5.3 | 5.9 | +1.6 | [−4.9, 6.8] | +1.3 [−5.6, 8.4] |
| F3 batchwise optimum − CDR-RO as used | +13.7 | [5.5, 26.8] | +16.3 | 5.1 | 0.0 | +8.7 | [3.2, 24.2] | +13.7 [3.2, 24.2] |
| F3 batchwise optimum − R6 as used | +3.8 | [1.6, 12.4] | +6.5 | 5.1 | 0.0 | −1.2 | [−0.04, 8.7] | +3.8 [−0.04, 8.7] |
| F3 batchwise optimum − CDR-RO batchwise optimum | +8.1 | [−2.9, 17.2] | +7.1 | 5.1 | 5.4 | +8.5 | [−2.7, 19.1] | +8.1 [−2.7, 19.1] |
| R7 batchwise optimum − CDR-RO as used | +7.7 | [−1.4, 20.4] | +10.0 | 4.5 | 0.0 | +3.2 | [−4.6, 18.6] | +7.7 [−4.6, 18.6] |
| R7 batchwise optimum − CDR-RO batchwise optimum | +2.1 | [−9.9, 10.6] | +0.7 | 4.5 | 5.4 | +3.0 | [−8.9, 12.5] | +2.1 [−8.9, 12.5] |
| F1 batchwise optimum − CDR-RO batchwise optimum | +7.0 | [−4.4, 15.7] | +5.9 | 4.7 | 5.4 | +7.7 | [−4.1, 18.8] | +7.0 [−4.1, 18.8] |
| A5 batchwise optimum − CDR-RO batchwise optimum | +8.8 | [−0.9, 16.3] | +7.5 | 4.7 | 5.4 | +9.6 | [0.1, 18.0] | +8.8 [0.1, 18.0] |
| K1 batchwise optimum − CDR-RO batchwise optimum | +1.3 | [−7.7, 6.9] | −0.2 | 4.8 | 5.4 | +1.9 | [−5.6, 8.4] | +1.3 [−5.6, 8.4] |

- F3 joint optimum − R6 as used: the difference is ≥ 0 in every resample by construction (R6 thresholds the same within-batch ranking, so its predictions are one of the candidate triples; minimum over resamples 0.16 pp, 100.0% of resamples > 0). The lower limit of that interval (2.0 pp) is therefore not evidence of headroom. The re-optimized statistic is biased upward (bootstrap mean 6.8 pp against the apparent 3.9 pp); after the optimism correction the F3 optimum (0.747) is 1.2 pp below R6 as used (0.759).
- Against the v2.3.0 text: F3 pooled 0.798 (v2.3.0, batchwise) → 0.798 (joint); over CDR-RO as used +13.7 [3.2, 24.2] → +13.8 [6.0, 27.0]; over R6 as used +3.8 [−0.04, 8.7] → +3.9 [2.0, 12.6]; over CDR-RO at its own optimum +8.1 [−2.7, 19.1] → +5.8 [−3.2, 13.5] (joint optimum for both arms; the point estimate falls because the joint search raises CDR-RO by 2.36 pp and F3 by 0.01 pp).

## Wording rule (plan, applied literally)

- The quantity is called "the empirical optimum of batch-specific thresholds, conditional on these scores and labels", not an upper bound.
- Upper limit of the re-optimized 95% interval of (F3 joint optimum − R6 as used) = **12.58 pp**, which is not below 5 pp. **"Little headroom remains above the anchored fusion" is not written; the headroom above the anchored fusion is described as not resolved.**

## Limitations

- Conditional on these scores and these 104 evaluation labels: one season, three batches, 29–41 endpoint sessions per batch. A different label policy or a refit changes the scores and with them every optimum.
- The empirical optimum is an in-sample maximum over 3 free thresholds; it overstates what thresholds chosen on such a sample reach on new sessions (optimism 4.4–8.2 pp across arms for the joint optimum). The optimism correction is itself a bootstrap estimate on the same 103 fruits and is not an estimate of a population-optimal threshold's performance.
- Percentile intervals of a re-optimized maximum are not bias-corrected: they are centred on the upward-biased bootstrap distribution and, for an optimum against the same ranking as used (F3 − R6), cannot fall below zero.
- The optimum is over one threshold per batch on a fixed ranking. It bounds nothing about other rankings, other fusion rules, or thresholds that vary within a batch.
- The bootstrap resamples fruits over the whole population (as the round scripts), not within batch; arms as used are not refitted in resamples, so training variability is not included.
- Post hoc: requested by a reviewer after all round 1–7 results were known; no registered decision depends on it.

## Files

- `oracle_thresholds_arms.csv` — per arm: as used, batchwise (v2.3.0 and with both boundaries), joint, joint − batchwise, optimism, corrected values, intervals.
- `oracle_thresholds_by_batch.csv` — per arm and batch: thresholds, fraction predicted Overripe, batch macro-F1 and boundary flags under both optima.
- `oracle_thresholds_contrasts.csv` — contrasts (joint and batchwise) with re-optimized, fixed-threshold and v2.3.0 intervals.
- `oracle_thresholds_bootstrap_draws.csv` — the 2,000 resample values behind the three planned contrasts.
- `verification.json` — brute-force and reproduction checks; `shipped_rerun/` — rerun of the shipped v2.3.0 script.
- `DEVIATIONS.md` — departures from and choices left open by the plan.
- Reproduce (repo root): `bash src/revision1/run_oracle.sh [OUT_DIR]`.
