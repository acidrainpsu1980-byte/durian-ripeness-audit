# Analysis plan, revision 2: Reviewer 5, second round (Digital, digital-4726002)

Status: written and committed on 11 December 2026, **before** any of the analyses below were run; tagged `prereg-revision2`.
The commit date is set by the committer, so the tag gives no third-party anchoring by itself; the push time recorded by the
hosting service is the only external timestamp. All analyses here are **post hoc**: they were designed after all labels, all
shipped results (including the among-Unripe date probe and the within-date contrast of revision 1b) and Reviewer 5's second
report had been seen. Before writing this plan we tabulated only the design (number of Unripe sessions per batch and capture
date; classes per capture date); no outcome of N1 or N2 was computed. Results are reported whatever they are.

Common settings as in `docs/ANALYSIS_PLAN_revision1b.md`: the 268 evaluation sessions, the common label, the ten fruit
partitions `fold_p0`-`fold_p9`, seed 42, one BLAS/OpenMP thread per fit, conda-forge environment of `environment.yml`.
Code `src/revision2/`, output `results/revision2/<analysis>/`, deviations in `results/revision2/DEVIATIONS.md`.

## N1. Is the capture date decodable from sensor features within a maturity batch?

Background. The shipped probe "capture date | Unripe" (`src/revision1b/b2_date_probe.py`) pools 159 Unripe sessions whose
capture dates are nested in the harvest batch (Immature 5 and 6 September: 38 and 21 sessions; Mature 19 and 20 September:
22 and 32; Overmature 23 and 24 September, 2 and 3 October: 6, 22, 16 and 2). A probe can therefore reach about three
quarters of that balanced accuracy by recognizing the batch.

Analysis. Two binary probes that hold the batch fixed:
- N1-I: Immature Unripe sessions, 5 versus 6 September (59 sessions, one per fruit);
- N1-M: Mature Unripe sessions, 19 versus 20 September (54 sessions, one per fruit).

Probe, features and folds exactly as the shipped date probe: standardized, class-balanced logistic regression, C tuned on
balanced accuracy in fruit-grouped inner folds (GroupKFold(3)); session-mean features of thermal (67), multispectral (121),
sound (265), RGB hand-crafted (95) and RGB EfficientNet-B0 embedding (1280); outer folds = the five folds of each of the ten
fruit partitions restricted to the subset. Chance = 0.5.

Reported per probe and feature set: pooled balanced accuracy per partition (mean, minimum, maximum over the ten partitions),
the corrected resampled 95% interval of the fold-level balanced accuracy minus chance (as shipped), and a permutation test on
the primary partition (1,000 permutations of the capture-day labels within the subset, whole pipeline including inner tuning
refitted, statistic = pooled balanced accuracy, one-sided p = (1 + number of permutations >= observed) / 1,001), with Holm
adjustment over the ten tests (five feature sets x two batches).

Descriptive only (no wording consequence): the same probe for Overmature, 24 September versus 2 October (22 and 16
sessions), where the recorded harvest day differs between the two capture days; and, for each pair of capture days, the
cross-tabulation of capture day with days since recorded harvest, camera model, thermal export quantization and fruit size
class where the audit tables hold these variables.

Known limit, stated in advance. Within a batch the two capture days differ by one day since harvest (Immature 0 versus 1,
Mature 1 versus 2), so a positive result cannot separate day-specific acquisition conditions from one further day after
harvest. It can only show that the date signal is not explained by maturity stage alone.

Wording rule. A feature set is called "decodable within the batch" if the ten-partition mean exceeds 0.5, the corrected
resampled interval excludes zero and the Holm-adjusted permutation p is below 0.05.
- (a) At least one feature set decodable in both batches: the text states that the capture day is decodable within a
  maturity stage, that the among-Unripe date signal is therefore not only a batch signal, and that within a batch the
  capture day coincides with one further day since harvest.
- (b) No feature set decodable in either batch: the text states that the within-batch capture day was not decodable and
  that maturity stage is sufficient to explain the among-Unripe probe.
- (c) Otherwise: results are given by batch and feature set without a general statement.
In all three cases the statements about the pooled among-Unripe probe in Sections 4.3 and 5.1 are reworded to "date or
batch" and "acquisition conditions, maturity stage at harvest or both".

## N2. Does the within-date RGB gain over the timing model survive masking of the image context?

Background. Within the ten capture dates that hold more than one class (138 sessions), adding the RGB procedure to the timing
model T raised the session-weighted within-date macro-F1 by 14.0 pp (ten-partition mean; 10 of 10 partitions; primary-partition
fruit-cluster bootstrap interval [5.5, 26.1]; `results/revision1b/b2_lodo/within_date_contrasts.csv`). The Ripe/Overripe label
derives from the days to capsule splitting, which an RGB image can show directly.

Analysis. T and T+S exactly as B2 of revision 1b (`src/revision1b/models.py`, unweighted; C tuned in fruit-grouped inner
folds), with S = the session class log-probabilities of the EfficientNet-B0 linear probe (candidate `efficientnetb0_probe` of
`src/nested_selection/cands.py`, same preprocessing and inner grid) fitted on four versions of the same embedding:
1. original crops (`intermediate_common/rgb/emb_efficientnetb0.npy`), the reference for this code path;
2. fruit-only crops (`intermediate_v15/emb_effb0_fruit_only.npy`);
3. stalk-free fruit-body crops (`intermediate_v15/emb_effb0_fruit_body.npy`);
4. context-only crops (`intermediate_v15/emb_effb0_context_only.npy`).
The embeddings are those shipped since v1.5 (Supplementary Table S16); no embedding is recomputed. The family is fixed to
the embedding probe because masked inputs exist only for it; the shipped T+RGB used the nested family selection, and version 1
shows how far the fixed family departs from it. Sensor probabilities are leakage-free as in B2: outer fold k from the fit on
the other four folds, training-fold probabilities from the fold-pair fits that exclude folds {k, j}.

Primary outcome: D = within-date macro-F1(T+S) minus within-date macro-F1(T), computed as in `src/revision1b/b2_lodo.py`
(macro-F1 over the labels present on each multi-class date, averaged over the ten dates weighted by sessions): ten-partition
mean, number of partitions with D > 0, and the primary-partition fruit-cluster bootstrap interval (2,000 resamples, seed 42).
Secondary: pooled macro-F1 over the 268 sessions with the corrected resampled interval; accuracy on Ripe and Overripe
sessions of the dates that hold both classes.

Wording rule. A version "retains the gain" if at least 9 of 10 partitions have D > 0 and the primary-partition bootstrap
interval excludes zero.
- Version 1 does not retain the gain: the fixed family does not reproduce the shipped contrast; all four results are
  reported and no statement about masking is made.
- Version 3 retains it and version 4 does not: the gain is carried by the fruit pixels; this is compatible with visible
  capsule splitting, which masking cannot remove, and is not evidence that RGB reads internal ripeness.
- Version 4 retains it: the gain is at least partly carried by image content outside the fruit.
- Neither 3 nor 4 retains it while 1 does: the gain is not localized by this analysis.
In every case Section 4.3 states that the Ripe/Overripe label derives from capsule splitting and that an RGB image can show a
split husk, so that the within-date RGB gain may reflect incorporation of the reference standard.

## C. Environment comparison (no hypothesis)

To answer N5, the stages that the reproduction notes report as environment-dependent are rerun in a second environment built
from PyPI wheels with the package versions of `environment.yml`, and, for the date probe, with the default number of threads.
Reported: which shipped tables differ, in how many cells and by how much (maximum absolute difference), and whether any
statement of the article changes. No model, threshold or text is selected on these runs.
