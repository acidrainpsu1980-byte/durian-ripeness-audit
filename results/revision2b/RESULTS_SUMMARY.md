# Revision 2b: sensitivity of the timing controls to the harvest dates of 13 sessions

Plan `docs/ANALYSIS_PLAN_revision2b.md` (commit 914915d, tag `prereg-revision2b`); code `src/revision2b/dates_sensitivity.py`;
tables in `results/revision2b/dates_sensitivity/`; deviations in `results/revision2b/DEVIATIONS.md`. Post hoc sensitivity analysis.

Variants. D0: the deposit as published (268 sessions; primary). D1: days since harvest = 1 for the nine sessions of fruits with a
default harvest date; the four fallen-fruit sessions removed (264). D2: all 13 sessions removed (255). Removed sessions are left out
of training and scoring of the metadata models and stackers; the sensor probabilities are the shipped ones.

Outcome under the rules of the plan: R1 applies. In D1 and in D2 every corrected resampled interval of (T+S) - T includes zero
(unweighted and balanced fits), so the statement that no sensor was shown to add information beyond acquisition timing stands.
The timing model T scored 0.832 (D1) and 0.831 (D2) against 0.833 (D0).

(a) Sensor-free controls: ten-partition fold-mean macro-F1 (accuracy)

| Control | D0, 268 sessions | D0 scored on the 264 | D1, 264 sessions | D0 scored on the 255 | D2, 255 sessions |
|---|---|---|---|---|---|
| Capture date (LR) | 0.787 (0.854) | 0.787 (0.851) | 0.789 (0.852) | 0.786 (0.846) | 0.788 (0.848) |
| Days since harvest (tree) | 0.759 (0.858) | 0.759 (0.856) | 0.757 (0.855) | 0.759 (0.851) | 0.757 (0.850) |
| Session order (LR) | 0.610 (0.794) | 0.610 (0.791) | 0.608 (0.791) | 0.610 (0.783) | 0.609 (0.784) |
| Date + days (tree) | 0.807 (0.883) | 0.807 (0.881) | 0.807 (0.882) | 0.806 (0.877) | 0.807 (0.878) |
| Timing model T: date + days + order (LR) | 0.833 (0.895) | 0.833 (0.894) | 0.832 (0.893) | 0.833 (0.890) | 0.831 (0.889) |

(b) T + S minus T: macro-F1 difference in pp [corrected resampled 95% CI]; partitions with a positive difference

| S added to T | D0 | D1 | D2 |
|---|---|---|---|
| thermal | −1.6 [−7.5, 4.3]; 2/10 | −1.7 [−8.0, 4.6]; 1/10 | −1.6 [−7.8, 4.6]; 1/10 |
| multispectral | +0.4 [−4.8, 5.7]; 6/10 | +0.6 [−4.6, 5.8]; 6/10 | +0.7 [−4.1, 5.6]; 6/10 |
| sound | +0.6 [−4.9, 6.1]; 4/10 | +0.5 [−5.1, 6.1]; 5/10 | +0.7 [−4.8, 6.2]; 5/10 |
| RGB | +2.6 [−3.4, 8.7]; 9/10 | +2.8 [−3.3, 8.8]; 9/10 | +2.9 [−3.2, 8.9]; 9/10 |
| thermal + sound + RGB mean | +3.2 [−3.4, 9.8]; 10/10 | +3.3 [−3.2, 9.7]; 10/10 | +3.5 [−3.0, 10.0]; 10/10 |
| four-sensor stacking | +1.7 [−4.9, 8.3]; 7/10 | +2.0 [−4.3, 8.3]; 8/10 | +2.1 [−4.2, 8.4]; 8/10 |

(c) Within-date macro-F1 on the ten multi-class dates, T + S minus T: ten-partition mean in pp (partitions with a positive difference); primary partition [fruit-cluster bootstrap 95% CI]

| S added to T | D0 | D1 | D2 |
|---|---|---|---|
| thermal | +1.1 (4/10); +6.0 [−1.5, 14.1] | +0.1 (4/10); +3.5 [−3.6, 10.4] | +0.3 (3/10); +4.3 [−3.4, 11.0] |
| multispectral | +7.0 (9/10); +1.9 [−3.9, 7.2] | +6.3 (9/10); +2.0 [−3.9, 7.8] | +4.6 (10/10); +2.1 [−4.2, 7.9] |
| sound | +4.8 (7/10); −0.4 [−3.8, 2.3] | +3.1 (6/10); −0.1 [−3.4, 2.6] | +3.6 (8/10); −0.1 [−3.7, 2.7] |
| RGB | +14.0 (10/10); +19.5 [5.5, 26.1] | +13.4 (10/10); +19.7 [7.6, 26.5] | +12.2 (10/10); +17.5 [6.7, 24.9] |
| thermal + sound + RGB mean | +12.3 (10/10); +12.6 [−2.0, 19.1] | +11.5 (10/10); +14.3 [0.9, 20.9] | +11.0 (10/10); +13.3 [2.3, 20.2] |
| four-sensor stacking | +9.5 (9/10); +14.5 [0.3, 19.9] | +8.4 (8/10); +12.0 [−0.7, 17.0] | +7.7 (9/10); +9.2 [−1.1, 14.3] |

D0 computed by the script equals the shipped B1 and B2 predictions and contrasts (`checks.csv`).

Secondary outcomes, as observed:
- Procedure minus control (`procedure_minus_control.csv`): the same seven intervals exclude zero in D1 as in D0 (multispectral below
  each of the four controls; RGB below date+days and below T; thermal below T). In D2 the interval of four-sensor stacking minus the
  days control also excludes zero (+7.6 pp [0.02, 15.1]; D0: +7.1 pp [-0.3, 14.6]).
- Within date (block c): the gain of T + RGB stays in 10 of 10 partitions (+13.4 and +12.2 pp against +14.0). The primary-partition
  bootstrap interval of the mean-rule fusion includes zero in D0 and excludes it in D1 and D2; that of four-sensor stacking
  excludes zero in D0 and includes it in D1 and D2.

Not rerun: leave-one-date-out, the masked RGB probes of revision 2 (N2), B3 and B4 (they hold none of the 13 sessions), N1, the
anchor-window and adaptation analyses.
