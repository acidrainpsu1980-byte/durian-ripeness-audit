# RA2 (empirical optimal thresholds) — deviations from, and choices left open by, `docs/ANALYSIS_PLAN_revision1.md`

Written with the results. Nothing in the plan's definitions (candidates, the two optima, tie rule of the joint search, bootstrap, optimism,
contrasts, wording rule) was changed. The items below are choices the plan left open, additions, and one item not done here.

1. **"The round-5 single-encoder arms"** are not enumerated in the plan. They were taken to be every frozen single-encoder probe stored in
   `results/round5/probe_sessions.parquet` (LOBO split), i.e. all models there except the fusion F3: A1–A6, the A1 variants A1b, A1c, A1p,
   A1s, A1w, and the ten vision probes V-{ms, rgb, thermal}-{CLIP, DINO, SIGLIP} and V-thermal_mm-DINO (21 arms). All are reported; none was
   dropped after seeing a result.
2. **Two arms outside the plan's list** (R7-A, R7-noRGB) are reported because they are rows of the v2.3.0 table
   (`results/round7/posthoc_oracle_headroom.csv`). They are marked `in_plan_list = False` / † and enter no planned contrast.
3. **Contrasts beyond the three planned ones** are tabulated for continuity with v2.3.0 and marked `in_plan = False`: the same three contrasts
   with the batchwise optimum, and the other five rows of the v2.3.0 contrast table (R7, F1, A5, K1 against CDR-RO) under both optima.
   The wording rule uses only the planned contrast F3 joint optimum − R6 as used.
4. **Candidates inside a bootstrap resample** (not specified by the plan): the unique scores of the sessions present in the resample, plus +∞,
   per batch — the plan's candidate definition applied to the resample. A threshold found in a resample is then applied unchanged to the
   original 104 sessions for the optimism term.
5. **Tie rule of the batchwise optimum** (the plan states a tie rule only for the joint search): the smallest maximizing threshold, as in the
   v2.3.0 script. In a resample where a batch holds one class only, the batch macro-F1 is at most 0.5 and the same rule applies.
6. **Exact ties in floating point**: values within 1e-12 of the maximum are treated as tied. Two different pooled macro-F1 values are sums of two
   fractions with denominators below 400 and differ by more than 1e-11, so this implements exact ties; the explicit-loop checks use the same rule.
7. **Score of R6**: the plan notes that R6 differs from F3 by a per-batch shift. R6 was searched on its own score (the shifted Ripe/Overripe
   logit of the round-6 refit of F3) rather than aliased to F3, and the identity of the optima was then verified (`verification.json`,
   `r6_equals_f3`): same within-batch order, same optimal predictions, identical apparent and bootstrap values.
8. **Additional reported quantities** not named in the plan: the optimism-corrected contrast (difference of corrected values), the bootstrap mean
   of each contrast, the fraction of resamples above 0 and at or above 5 pp, the per-batch thresholds and boundary flags, the number of sessions
   whose prediction differs between the joint and the batchwise optimum, and the fixed-threshold interval of the joint optimum (next to the
   shipped v2.3.0 interval, which is for the batchwise optimum).
9. **Not done here — `run_all.sh`.** The plan's common controls ask for the revision-1 outputs to be added to `run_all.sh`. This branch does not
   edit `run_all.sh` (four analyses are developed in parallel branches); the stage is provided as `src/revision1/run_oracle.sh [OUT_DIR]`, which
   reruns the shipped v2.3.0 script with comparison, runs the new analysis and, for another `OUT_DIR`, compares the regenerated tables with the
   shipped ones. It has to be called from `run_all.sh` when the branches are integrated.
10. **Location of this file.** The plan names `results/revision1/DEVIATIONS.md`; this track's deviations are kept in its own subdirectory so
    that the parallel branches do not write the same file.
11. **Shipped files not touched.** `src/foundation/posthoc_oracle_headroom.py` (whose docstring calls the batchwise value "an upper bound") and
    `results/round7/posthoc_oracle_headroom*.csv` are unchanged; the corrected description is in this directory's `RESULTS_SUMMARY.md`.
