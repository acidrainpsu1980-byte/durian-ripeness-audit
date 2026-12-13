# Revision 2b: deviations from docs/ANALYSIS_PLAN_revision2b.md and run notes

Plan commit 914915d (tag `prereg-revision2b`): committed on 13 December 2026 (22:28 +07:00) together with the analysis script
`src/revision2b/dates_sensitivity.py`, pushed on 13 December 2026 at 22:11 UTC (14 December, 05:11 +07:00). The run that produced
the shipped tables started after the push (22:11 UTC) on the authors' CPU machine, conda-forge environment of `environment.yml`,
OMP_NUM_THREADS = 4. The script was not changed after the plan commit.

1. Before the plan commit the script was run once in test mode on the shipped configuration only (variant D0, partition p0): it
   checks that D0 reproduces the shipped predictions and writes no table. No fit of D1 or D2 was made before the push.
2. One run produced the shipped tables (about 35 minutes). `checks.csv`: the D0 predictions of the script equal the shipped B1
   and B2 predictions in all 110 model-partition pairs, and the D0 contrasts equal `results/revision1b/b2_beyond_timing/contrasts.csv`.
3. Secondary outcome (c) of the plan ("the same with class_weight = 'balanced'") was applied to the control scores and to the
   primary contrasts (T+S) - T. The procedure-minus-control contrasts and the within-date contrasts were computed with the
   unweighted fits only.
4. Observations not anticipated in the plan and not covered by a rule: (i) on the primary partition the bootstrap interval of the
   within-date contrast changes sides for two fusions between D0 and D1/D2 (mean rule: includes zero in D0, excludes it in D1 and
   D2; four-sensor stacking: the reverse); (ii) in D2 the corrected resampled interval of four-sensor stacking minus the days
   control has a lower limit of +0.02 pp (D0: -0.32 pp). Both are reported in `RESULTS_SUMMARY.md`.
5. Outcome under the rules: R1 (every interval of (T+S) - T includes zero in D1 and D2, unweighted and balanced).
6. Limits kept from the plan: no sensor model was refitted, so the sensor probabilities come from models trained with the 13
   sessions; the corrected harvest date of the nine fruits is the depositors' estimate, not a deposited value; leave-one-date-out,
   the masked RGB probes (N2) and the adaptation analyses were not rerun.
7. Verification: `bash src/revision2b/run_rev2b.sh` regenerated the tables once in the same working tree and environment (not
   a fresh copy of the package); see `verification_rev2b.txt`.
