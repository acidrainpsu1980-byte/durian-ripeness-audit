# Revision 2: deviations from docs/ANALYSIS_PLAN_revision2.md and run notes

Plan commit f5b5c68 (tag `prereg-revision2`), committed and pushed on 11 December 2026 (02:29 UTC) before any run below.
All runs: 11 December 2026, authors' CPU machine, conda-forge environment of `environment.yml`, one BLAS/OpenMP thread per fit.

## N1 (within-batch date probe, `src/revision2/n1_within_batch_date_probe.py`)

1. One run produced the shipped tables. A first launch ended at once because the script file had not been written; it produced
   no result.
2. The 1,000 permutations of the primary partition were distributed over 8 worker processes, each fit single-threaded; the
   permutations are drawn once per subset (seed 42) before the workers start, so the result does not depend on the workers.
3. In a subset of 54 or 59 sessions some outer test folds hold sessions of one capture day only. Their fold-level balanced
   accuracy is then the recall of that day (scikit-learn warns "y_pred contains classes not in y_true"). The pooled balanced
   accuracy per partition, which the wording rule and the permutation test use, is not affected.
4. Descriptive covariates: days since recorded harvest, camera model and size class were tabulated (`covariates.csv`). The
   thermal export quantization is not held per session in the audit tables and was not tabulated.
5. What the covariates show (not anticipated in the plan). In the Immature batch the capture day coincides with the size
   class (5 September: classes A and B, 38 sessions; 6 September: class C, 21 sessions) and with the camera use (5 September:
   one camera, Canon EOS R50 or M50 Mark II, in 37 of 38 sessions; 6 September: both cameras in 20 of 21 sessions). The Immature result
   therefore cannot separate the capture day from fruit size or camera. In the Mature batch all sessions were photographed with
   the M50 Mark II and each capture day holds all three size classes (19 September: 10/6/6; 20 September: 7/11/14 for A/B/C),
   so only the day since harvest (1 versus 2) coincides with the capture day.
6. Outcome under the wording rule: all five feature sets are "decodable within the batch" in both batches (case a).

## N2 (masked within-date RGB contrast, `src/revision2/n2_within_date_rgb_masked.py`)

1. One run produced the shipped tables (about 60 minutes, 8 worker processes).
2. The outer-fold capture probabilities of version 1 (original crops) differ from the shipped fits of
   `intermediate_v14/fits/p*/rgb__efficientnetb0_probe.npz` by at most 0.016 (`checks.csv`). The shipped fits ran with four BLAS
   threads; this script uses one, and the L-BFGS logistic fits are known to change by up to 0.016 between one and four threads
   (`REPRODUCE.md`, Threads). The timing model T gives the same prediction as the shipped revision-1b model for all 268
   sessions in all ten partitions.
3. Version 1 uses the fixed embedding-probe family, the shipped T+RGB the nested family selection: 13.2 pp (10 of 10
   partitions, primary interval [2.0, 22.7]) against the shipped 14.0 pp (10 of 10, [5.5, 26.1]).
4. Outcome under the wording rule: versions 1, 2 and 3 retain the gain; version 4 (context only) does not
   (case "version 3 retains it and version 4 does not").
5. Addition not in the plan, made after the N2 results were seen (`src/revision2/n2_posthoc_localization.py`): accuracy on all
   Ripe and Overripe sessions of the ten multi-class dates (92 sessions) and the share of correct predictions per date and
   class. The planned secondary outcome covers only the eight dates that hold both Ripe and Overripe sessions (74 sessions) and
   so leaves out the 17 Ripe sessions of 23 September and the Overripe session of 24 September. Both are reported; the
   addition is descriptive and has no wording rule.

## C (environment comparison)

1. The thread comparison of the date probe was run (4 of 1,100 fold-level values differ by at most 0.061; the pooled balanced
   accuracy of 2 of 22 summary rows changes by at most 0.0008).
2. The rerun in an environment built from PyPI wheels was not carried out. The known difference is that of the test of
   30 November 2026 (`results/lobo_table.csv`, at most 0.0125; the run stops at the first differing table, so later stages
   were not compared). See `results/revision2/environment_comparison/README.md`.
3. Round-5 embeddings (Reviewer 5, N5: deposit requested). Shipped since v2.6.1 in `intermediate_r5emb/` (four embeddings and four
   index files, 71 MB; all md5 sums equal `docs/round5/emb_md5_list.txt`). Table S39b (B5b) was regenerated identically from them
   (`verification_r5emb.txt`). Correction: this item said in v2.6.0 that two attempts to copy the files "transferred no file". That was
   wrong; the transfers had succeeded and the check had looked in the wrong folder. The embeddings were therefore missing from v2.6.0
   because of that error, not because they could not be copied.
