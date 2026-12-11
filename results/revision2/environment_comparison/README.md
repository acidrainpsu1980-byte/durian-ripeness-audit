# Revision 2, C: environment and thread comparison (Reviewer 5, round 2, N5)

No hypothesis; plan section C of `docs/ANALYSIS_PLAN_revision2.md`.

## Threads (run on 11 December 2026)

`src/revision1b/b2_date_probe.py` was rerun in the conda-forge environment with its single-thread limit removed (default
OpenBLAS/OpenMP threads, 8 on the authors' machine) and compared with the shipped single-threaded tables.

- Fold-level values: 4 of 1,100 differ, by at most 0.061 (`date_probe_threads_fold_differences.csv`). All four belong to the
  1280-dimensional RGB-embedding probes (capture date: 3 folds, at most 0.036; capture date among Ripe/Overripe sessions:
  1 fold, 0.061). The first multi-threaded run of revision 1b had 9 such values (`results/revision1b/DEVIATIONS.md`, item 6);
  the number varies between runs.
- Summary table: 2 of 22 rows differ; the ten-partition pooled balanced accuracy changes by at most 0.0008 (0.4858 against
  0.4864 and 0.3696 against 0.3704) and the interval limits by at most 0.0013 (`date_probe_threads_summary.csv`).
- No statement of the article depends on these differences. The other 20 probes (thermal, multispectral, sound, RGB
  hand-crafted, label only) were identical.

Other thread effects already documented in `REPRODUCE.md`: with one BLAS thread instead of four or more, three L-BFGS
logistic-regression fits of the main pipeline (multispectral LR, MobileNetV2 and EfficientNet-B0 probes) change their
probabilities by up to 0.016; `run_all.sh` therefore fixes four threads.

## PyPI wheels (deviation from the plan: not extended)

The plan foresaw a rerun of the environment-dependent stages in an environment built from PyPI wheels. It was not carried out
in this revision. What is known is the test of 30 November 2026: with the PyPI wheels of the same package versions (NumPy and
SciPy linked to Apple Accelerate instead of OpenBLAS), `run_all.sh` stopped at its first comparison, the leave-one-batch-out
table `results/lobo_table.csv`, with a maximum absolute difference of 0.0125 and two differing text cells. Because the script
stops at the first difference, the later stages were not compared under PyPI wheels, and how many further tables differ is not
known. The conda-forge environment of `environment.yml` reproduced all 406 comparisons (`audit/verification_log_v2.5.0.txt`).
