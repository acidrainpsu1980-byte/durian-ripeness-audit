# Analysis plan, revision 2b: harvest dates of 13 sessions (sensitivity of the timing controls)

Status: written and committed on 13 December 2026, **before** any of the analyses below were run; tagged `prereg-revision2b`.
The commit date is set by the committer, so the tag gives no third-party anchoring by itself; the push time recorded by the
hosting service is the only external timestamp. The analysis is **post hoc** and is a sensitivity analysis: it was designed
after all labels and all shipped results (release v2.6.1) had been seen, and after the reply of the dataset authors of
10 December 2026. Before writing this plan we made two computations for this question: a listing of the 13 sessions and of
the values of `days_from_recorded_harvest` on 24 September 2025 (design only), and one timing run of the unmodified script
`src/revision1b/b1_metadata.py`, which reproduced the shipped tables. No model has been fitted with changed dates or with
sessions excluded. Results are reported whatever they are.

## Background

Thirteen fruits of the Overmature batch have one evaluation session each, on 24 September 2025, with the common label Unripe
and `days_from_recorded_harvest` = -5, because the log gives 29 September 2025 as their harvest date. According to the
dataset authors (personal communication, 10 December 2026):
- for nine fruits (148, 149, 150, 152, 169, 170, 171, 173, 175) the workbook holds no harvest date and 29 September is a
  filled default; 23 September is "the likely true date";
- four fruits (155, 177, 178, 183) are fallen fruit collected on 29 September already ripe; their image and reference labels
  "are not paired observations".
The other Unripe Overmature sessions of 24 September have `days` = 0 (one session) or 1 (eight sessions).

The feature `days` enters three sensor-free controls of revision 1b (M-days, M-date+days and the timing model T) and, through
T, the contrasts "sensor beyond timing" (T+S minus T). The value -5 occurs only in these 13 sessions, all Unripe.

## Variants

- **D0** (shipped, remains the primary analysis): the deposit as published, 268 sessions.
- **D1** (corrected dates): `days` = 1 for the nine sessions (harvest 23 September 2025); the four fallen-fruit sessions are
  removed from training and from scoring of every metadata model and stacker. 264 sessions.
- **D2** (exclusion): all 13 sessions are removed from training and from scoring. 255 sessions.

D0 stays primary because the corrected date is the depositors' estimate and not a deposited value. To separate the effect of
the `days` values from the effect of removing sessions, the shipped D0 predictions are also scored on the 264 sessions of D1
and on the 255 sessions of D2.

## Models and procedure

Exactly as revision 1b, B1 and B2 (`docs/ANALYSIS_PLAN_revision1b.md`; `src/revision1b/models.py` unchanged): M-date, M-days,
M-order, M-date+days and T, and T+S for the six Table-4 procedures (thermal, multispectral, sound, RGB, thermal+sound+RGB mean
rule, four-sensor nested stacking); ten fruit partitions, five outer folds, fruit-grouped inner tuning (GroupKFold(3)),
unweighted fits (primary) and class_weight = 'balanced' (sensitivity); seed 42; OMP_NUM_THREADS = 4 as in `run_rev1b.sh`.
The sensor probabilities are the shipped ones (outer-fold and inner out-of-fold probabilities as in
`src/revision1b/b2_beyond_timing.py`); no sensor model is refitted. The sensor models never use `days`, but they were trained
with the 13 sessions included; this is a stated limit of D1 and D2. Fold-level scores are computed on the remaining sessions
of each outer fold; the corrected resampled interval keeps n_test/n_train = 0.25.

## Outcomes

Primary:
1. ten-partition fold-mean macro-F1 (and accuracy) of T, M-days and M-date+days in D1 and D2, beside D0 on the same sessions;
2. D = (T+S) - T for the six procedures in D1 and D2: ten-partition fold-mean difference in macro-F1 with the corrected
   resampled 95% interval, number of partitions with D > 0, and the fruit-cluster bootstrap interval on the primary partition
   (2,000 resamples), with the wording rule of revision 1b (a sensor "adds information beyond acquisition timing" only if the
   lower bound of the corrected resampled interval exceeds zero).

Secondary: (a) each Table-4 procedure minus each of M-date, M-days, M-date+days and T; (b) the within-date stratified contrast
of revision 1b (macro-F1 within each multi-class date, session-weighted mean; T+S minus T and S minus T; ten-partition mean,
partitions favouring, bootstrap interval on the primary partition), with the multi-class dates determined on the sessions of
the variant; (c) the same with class_weight = 'balanced'.

## Rules fixed before the run

- R1. If in D1 and in D2 every corrected resampled interval of (T+S) - T includes zero, the statement "no sensor was shown to
  add information beyond acquisition timing" stands and the manuscript reports the sensitivity values.
- R2. If a lower bound exceeds zero for any procedure in D1 or D2, the manuscript reports it for that procedure and qualifies
  the statement in the Abstract, Sections 4.3 and 5.1 and the Conclusions as dependent on the date correction.
- R3. The change of the macro-F1 of T, M-days and M-date+days is reported whatever its sign.
- No variant is added after the results are seen; anything added later is marked as such in `results/revision2b/DEVIATIONS.md`.
- Intervals are descriptive; no multiplicity adjustment (as revision 1b, B2).

## Not rerun

Leave-one-date-out (T is fitted without the date); B3 and B4 (the 13 sessions are intake sessions, none is among the 106
endpoint sessions); N1 (no `days` feature); N2 with the masked RGB probes (about 60 minutes per variant; the within-date
contrast of the shipped nested RGB procedure is covered by secondary outcome b); the anchor-window and adaptation analyses.
The four fallen-fruit sessions stay in the shipped sensor benchmarks.

## Checks

D0 computed by the new script must reproduce the shipped three-class predictions of B1 (`results/revision1b/b1_metadata`) and
the shipped contrasts and predictions of B2 (`results/revision1b/b2_beyond_timing`) to within 1e-9; the script stops otherwise.

Code `src/revision2b/dates_sensitivity.py`; output `results/revision2b/dates_sensitivity/`; deviations in
`results/revision2b/DEVIATIONS.md`.
