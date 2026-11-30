# Analysis plan — revision 1 reanalyses (manuscript digital-4726002)

Written 30 November 2026, after the four reviews of 27–29 November 2026 and before any of the analyses below was fitted or scored.
Tag: `prereg-revision1`. Package state at the time of writing: v2.3.2 (d145cad).

## 0. Status of these analyses

- All four analyses were requested by reviewers. They are **post hoc sensitivity analyses**, not new hypotheses, and they do not
  replace the registered primary analyses of rounds 1–7, which stay as reported.
- Known when this plan was written: every result of v2.3.2, and the following facts read from shipped files without fitting anything:
  `src/anchor_physics/prepare.py` accepts as intake anchor the earliest session of a fruit with `days_from_recorded_harvest <= 4`
  and no lower bound; 13 anchors have `days_from_recorded_harvest = -5` (fruits 148, 149, 150, 152, 155, 169, 170, 171, 173, 175, 177,
  178, 183; captured 24 Sep 2025, harvest logged 29 Sep 2025; each fruit has exactly one session; all are in the 268-session set with
  common label Unripe). No number of RA1–RA4 had been computed.
- Everything below is reported whatever the outcome. Deviations go to `results/revision1/DEVIATIONS.md`.

## RA1. Temporal window of the intake anchor (Reviewer 4, comment 1)

**Intended window.** The intake session of a fruit is its earliest capture session if `0 <= days_from_recorded_harvest <= 4`. The
registered implementation applied only the upper bound; this is recorded as a deviation of rounds 1–7.

**Uncertain-date sessions.** A session with `days_from_recorded_harvest < 0` has contradictory records (captured before the logged
harvest). The deposit holds no independent harvest timestamp and the depositors were not queried, so the records cannot be reconciled.
Such sessions get the status *uncertain*: they are **not anchors and not endpoints**. They are excluded from every anchor statistic
(feature and mel standardization, logit shift, AdaBN, intake centring, intake-only probes, batch decodability), from every
endpoint set (scoring, endpoint-knock adaptation, prior and rank adaptation) and from fruit pairing. Their common label is not changed
and they stay in three-class training sets, because the uncertainty concerns the date, not the label.

**Variants.** W0 = as registered (`<= 4`). W1 = strict window with uncertain sessions isolated (the sensitivity analysis).

**What is rerun.** Every arm of rounds 1–7 whose inputs depend on the anchor set, under W0 and W1 **with the same code, on the same
platform, in the same run**, so that a difference is attributable to the window alone: round 1 (anchored standardization M1, logit
shift M3, EM M4, AdaBN M5, classical and physics arms, anchor sensitivity), rounds 2–3 (candidates built on M5 and their nested
selection), round 4 (check that no pair changes), round 5 (intake-only probe, batch decodability), round 6 (anchored shift), round 7
(`fit7`, all arms). Arms that provably do not read the anchor set are listed with the code evidence instead of being rerun.
W0 must reproduce the shipped results: exactly (max |diff| <= 1e-9) where the shipped computation is rerun on the same platform;
where a knock CNN is retrained on another platform, the W0-versus-shipped difference is reported next to the W1-versus-W0 difference.

**Reported.** Anchor counts per batch; the uncertain sessions; endpoint populations (106 and 104 are expected to be unchanged, which is
checked, not assumed); CDR-RO; the primary contrast of every round under W0 and W1 with fruit-cluster bootstrap 95% CI and the
registered decision; the round-7 wording conditions.

**Wording rule.** "Unchanged" is written only if no registered decision changes and every primary contrast moves by less than 1 pp.
Otherwise the W1 figures are given in the main text beside the registered ones and the changed items are named.

## RA2. Empirical optimal thresholds (Reviewer 4, comment 2)

**Candidates.** For each held-out batch: every unique score of the arm in that batch (Overripe if score >= t), plus t = +infinity
(every session Ripe). The smallest score gives "every session Overripe", so both constant-class boundaries are included.

**Two optima, both reported.** (a) *Batchwise*: each batch's macro-F1 maximized separately, then pooled (the v2.3.0 calculation, now
with the all-Ripe boundary). (b) *Joint*: exhaustive search over the product of the three candidate sets for the triple that maximizes
the **pooled** endpoint macro-F1 over the 104 sessions. Ties: the triple found first with batches in the order Immature, Mature,
Overmature and thresholds ascending.

**Arms.** CDR-RO, K1, the round-5 single-encoder arms, A1ft, F1, F3, R6, R7, R7-nc, R7-ce. (R6 differs from F3 by a per-batch shift,
so its optimum equals that of F3; this is verified.)

**Uncertainty.** Fruit-cluster bootstrap, 2,000 resamples, seed 42, resampling as in the round scripts. Thresholds are **re-optimized in
every resample** for each arm of a contrast. Reported: the apparent optimum; the bootstrap optimism (mean over resamples of the
resample-optimal thresholds' score on the resample minus their score on the original sample) and the optimism-corrected value; percentile
intervals with re-optimization; and, for comparison only, the v2.3.0 fixed-threshold intervals.

**Contrasts.** F3 joint optimum minus CDR-RO as used; minus R6 as used; minus the CDR-RO joint optimum.

**Wording rule.** The quantity is called "the empirical optimum of batch-specific thresholds, conditional on these scores and labels",
not an upper bound. "Little headroom remains above the anchored fusion" is written only if the upper limit of the re-optimized interval
of (F3 joint optimum − R6) is below 5 pp; otherwise the headroom is described as not resolved.

## RA3. Label policy (Reviewer 4, comment 4)

Exclusion sets as in v2.2: `excl_disputed` (12 sessions), `excl_loginc` (19), `excl_harvest` (34).

**(a) Repeated partitions.** The ten frozen partitions p0–p9. Models: knock CNN, thermal SVM-RBF, RGB EfficientNet-B0 probe and their
mean rule. Four cells per set: trained on all / scored on all (primary); trained on all / scored without the set (score-only);
trained without / scored without (retrained); trained without / scored on all. Statistic: pooled macro-F1 of fusion minus sound per
partition; across partitions the mean, the corrected resampled interval used in the main text, and the number of partitions with a
positive difference. The knock CNN is refitted on the GPU for all ten partitions, as were the shipped ten-partition CNN fits; the
shipped CPU fit of p0 is reported beside it.

**(b) Batch-held-out analyses.** CDR-RO (knock CNN), F3 and R6 are refitted leaving out each set from training, and scored with and
without it, on the round-4 endpoint population, with the registered anchor rule (W0). Contrasts: R6 − CDR-RO and F3 − CDR-RO.

**(c) Deletion variability.** Matched random-removal controls on the primary partition: 20 draws per set, matched by batch and class,
seed = 1000 + draw number; the three shipped draws of the strictest set are kept as reported and are not counted among the 20. Reported:
the distribution of the fusion − sound difference over draws and the position of the questionable-set result in it (count of draws at
or above it). No p-value is claimed from this.

**Wording rule.** The abstract states the fusion result "under the primary label policy". The retrained gain is called
"consistent across partitions" only if the corrected interval across the ten partitions excludes zero for at least two of the three
sets; otherwise it is described as dependent on the partition as well as on the label policy.

## RA4. Planning calculation (Reviewer 2, comment 11; Reviewer 4, comment 7)

The fruit-level power illustration is recomputed with the paired variability of three contrasts on the round-6 population:
probability-mean foundation fusion (F1) − CDR-RO (the source used so far), R6 − CDR-RO (the contrast proposed for confirmation) and
F3 − CDR-RO. For each: the half-width scaling constant and the number of fruits for 80% power under (i) "the 95% interval excludes zero"
and (ii) the complete superiority criterion of Section 3.4, for the true effects already tabulated. What the shipped script implements
is stated from its code. Between-harvest variation stays outside this calculation (`harvest_scenarios.py`).
Portability: the three absolute-path reads in `src/protocol/power_analysis.py` (lines 217–219) are removed and all of `src/` is
searched for machine-specific paths.

## Controls common to RA1–RA4

- No label of a held-out batch enters any anchor statistic, threshold used as a method, pairing or selection; the oracle thresholds of
  RA2 use those labels by definition and are reported as a diagnostic.
- Outputs: `results/revision1/` (one subdirectory per analysis), added to `run_all.sh` with comparison against the shipped files.
- Clean-environment record for the release that carries these results: levels A (with `LABELSENS=1 ANCHOR=1`), B (`REFIT=1`) and
  C (`RAW=1 CNN=1`) in a new conda environment built from `environment.yml`, in a fresh copy, logged separately.
