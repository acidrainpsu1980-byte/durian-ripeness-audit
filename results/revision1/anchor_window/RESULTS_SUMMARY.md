# RA1 — temporal window of the intake anchor (Reviewer 4, comment 1): results

Analysis plan: `docs/ANALYSIS_PLAN_revision1.md`, section RA1 (tag `prereg-revision1`, commit bac094e). Post hoc sensitivity analysis; the registered results of rounds 1–7 (v2.3.2, `results/`) are not replaced. Deviations: `DEVIATIONS.md` in this directory.

## 1. Windows

- **W0 (registered).** Anchor = earliest capture session of a fruit with `days_from_recorded_harvest <= 4`; no lower bound. Every other session was treated as an endpoint by complement (`~anchor`).
- **W1 (intended window, sensitivity analysis).** Intake = earliest capture session with `0 <= days_from_recorded_harvest <= 4`. A session captured before the logged harvest date (`days < 0`) is **uncertain**: neither anchor nor endpoint. Every other session is an endpoint. The records were not reconciled (no independent harvest timestamp in the deposit; depositors not queried).
- Switch: `DURIAN_ANCHOR_WINDOW=W0|W1` in `src/anchor_physics/prepare.py` (default W0, byte-identical anchor table). Under W1 `anchor_sessions.csv` carries a `status` column (intake / endpoint / uncertain) and every script takes its endpoint set from that status (`src/anchor_physics/anchor_window.py`) instead of the complement of the anchor set.

## 2. Anchor counts and the uncertain sessions

All 315 sessions: 162 anchors under W0, 149 under W1, 13 uncertain. The 13 uncertain sessions are the single sessions of 13 fruits of the Overmature batch (fruits 148, 149, 150, 152, 155, 169, 170, 171, 173, 175, 177, 178, 183), captured 2025-09-24, harvest logged 5 days later; all are in the 268-session evaluation set with common label Unripe (fruit-log ripening status: Unripe 9, Ripe 3, Overripe 1). No other batch loses an anchor.

| scope | batch | sessions | anchors_W0 | intake_W1 | uncertain_W1 | endpoints_W0_complement | endpoints_W1 |
|---|---|---|---|---|---|---|---|
| all 315 sessions | Immature | 138 | 59 | 59 | 0 | 79 | 79 |
| all 315 sessions | Mature | 96 | 54 | 54 | 0 | 42 | 42 |
| all 315 sessions | Overmature | 81 | 49 | 36 | 13 | 32 | 32 |
| all 315 sessions | all | 315 | 162 | 149 | 13 | 153 | 153 |
| 268 evaluation sessions (four sensors) | Immature | 93 | 59 | 59 | 0 | 34 | 34 |
| 268 evaluation sessions (four sensors) | Mature | 95 | 54 | 54 | 0 | 41 | 41 |
| 268 evaluation sessions (four sensors) | Overmature | 80 | 49 | 36 | 13 | 31 | 31 |
| 268 evaluation sessions (four sensors) | all | 268 | 162 | 149 | 13 | 106 | 106 |

Captures behind the anchor statistics (thermal, multispectral, RGB images; verified knock recordings and knocks):

| batch | anchor_captures_thermal_W0 | anchor_captures_thermal_W1 | anchor_captures_multispectral_W0 | anchor_captures_multispectral_W1 | anchor_captures_rgb_W0 | anchor_captures_rgb_W1 | anchor_knock_recordings_W0 | anchor_knock_recordings_W1 | anchor_knocks_W0 | anchor_knocks_W1 |
|---|---|---|---|---|---|---|---|---|---|---|
| Immature | 349 | 349 | 524 | 524 | 473 | 473 | 97 | 97 | 2680 | 2680 |
| Mature | 335 | 335 | 386 | 386 | 329 | 329 | 69 | 69 | 1963 | 1963 |
| Overmature | 292 | 214 | 322 | 241 | 293 | 215 | 95 | 69 | 2957 | 2139 |
| all | 976 | 898 | 1232 | 1151 | 1095 | 1017 | 261 | 235 | 7600 | 6782 |

Tables: `anchor_sessions_W1.csv` (every session with its status), `uncertain_sessions.csv`, `anchor_counts.csv`.

## 3. Endpoint populations and CDR-RO

Checked, not assumed: the endpoint populations are the same sets of sessions under W0 and W1 (106 sessions of rounds 1–3: identical = True; 104 sessions of rounds 4–7: identical = True); uncertain sessions inside either population: 0.

| population | batch | sessions | fruits | ripe | overripe |
|---|---|---|---|---|---|
| 106 | Immature | 34 | 34 | 23 | 11 |
| 106 | Mature | 41 | 41 | 21 | 20 |
| 106 | Overmature | 31 | 30 | 13 | 18 |
| 106 | all | 106 | 105 | 57 | 49 |
| 104 | Immature | 34 | 34 | 23 | 11 |
| 104 | Mature | 41 | 41 | 21 | 20 |
| 104 | Overmature | 29 | 28 | 12 | 17 |
| 104 | all | 104 | 103 | 56 | 48 |

CDR-RO (capture-day rule on the round-1 M0 knock CNN; the network does not read the anchor set and was not refitted), endpoint macro-F1 over Ripe/Overripe with a fruit-cluster percentile bootstrap interval (2,000 resamples, seed 42, computed in `summarize.py`):

| window | population | macro_f1_RO | ci_lo | ci_hi | accuracy |
|---|---|---|---|---|---|
| registered | 106 | 0.656 | 0.559 | 0.741 | 0.670 |
| registered | 104 | 0.661 | 0.567 | 0.755 | 0.673 |
| W0 | 106 | 0.656 | 0.559 | 0.741 | 0.670 |
| W0 | 104 | 0.661 | 0.567 | 0.755 | 0.673 |
| W1 | 106 | 0.656 | 0.559 | 0.741 | 0.670 |
| W1 | 104 | 0.661 | 0.567 | 0.755 | 0.673 |
| W1 with endpoints = not anchor (complement trap; illustration only, not used) | 119 | 0.617 | 0.533 | 0.704 | 0.597 |

The last row is the complement trap, shown only to document it: had the 13 sessions that lose anchor status been left in `~anchor`, they would have been scored as endpoints although all carry the label Unripe. No analysis here uses that set.

## 4. Which arms read the anchor set (code evidence) and what was rerun

`arm_dependence.csv` lists, for every arm family of rounds 1–7, the statement that reads (or does not read) the anchor set with file and line, how it was rerun, and the observed W1-versus-W0 change. 23 of 46 families do not use an anchor statistic (they read nothing, or only use the status to select rows); `summarize.py` asserts that these are identical under W0 and W1 (session probabilities within 1e-9, pooled endpoint scores exactly). Scripts that read the anchor table at all: `anchor_sens.py`, `anchor_window.py`, `baselines.py`, `cnn_adapt.py`, `evaluate.py`, `lobo_classical.py`, `paired_cnn.py`, `prepare.py`, `round2.py`, `round3.py`, `round4.py`, `within_batch.py`, `cnn_common.py`, `beats_ft.py`, `round5.py`.

| round | arm family | reads anchor set | rerun | max abs prob. diff W1 vs W0 | max abs pooled score change W1 vs W0 (pp) | max abs pooled score change W0 vs registered (pp) |
|---|---|---|---|---|---|---|
| 1 | knock CNN M0 (LOBO; the network behind CDR and CDR-RO) | no | not refitted (does not read the anchor set); the shipped fit is used under both windows | 0.00 | 0.00 | 0.00 |
| 1 | knock CNN M1 (anchored mel standardization; LOBO and primary partition) | anchor statistic | refitted under W0 and W1 on the GPU host (RTX 3090 Ti, CNN_DEVICE=cuda, deterministic cuDNN, TF32 off); 8 fits per window | 0.95 | 1.32 | 8.94 |
| 1 | knock CNN M2 (unanchored standardization over all verified knocks of the batch) | no | not refitted (does not read the anchor set); the shipped fit is used under both windows | 0.00 | 0.00 | 0.00 |
| 1 | knock CNN M3 (anchored logit shift on M0) | anchor statistic | recomputed under W0 and W1 on the GPU host, CPU only from the shipped M0 networks (cnn_adapt.py) | 0.06 | 0.43 | 0.00 |
| 1 | knock CNN M4 (prior-shift EM on M0) | no | recomputed under W0 and W1 on the GPU host, CPU only (cnn_adapt.py) | 0.00 | 0.00 | 0.00 |
| 1 | knock CNN M5 (AdaBN on the held-out batch's anchor knocks) | anchor statistic | recomputed under W0 and W1 on the GPU host, CPU only from the shipped M0 networks (cnn_adapt.py) | 0.08 | 0.00 | 0.00 |
| 1 | knock CNN M6 (AdaBN on all verified knocks of the held-out batch) | no | recomputed under W0 and W1 on the GPU host, CPU only (cnn_adapt.py) | 0.00 | 0.00 | 0.00 |
| 1 | classical and probe models M0, M2, M4 (thermal SVM, RGB probe, sound LR, physics LR, physics baselines) | no | recomputed under W0 and W1 on the Mac (CPU, scikit-learn 1.9.1) | 0.00 | 0.00 | 0.00 |
| 1 | classical and probe models M1 (anchored feature standardization) | anchor statistic | recomputed under W0 and W1 on the Mac (CPU, scikit-learn 1.9.1) | 0.34 | 2.04 | 0.00 |
| 1 | classical and probe models M3 (anchored logit shift) | anchor statistic | recomputed under W0 and W1 on the Mac (CPU, scikit-learn 1.9.1) | 0.14 | 5.87 | 0.00 |
| 1 | probability means tsr_mean and hybrid, variants M0, M2, M4 | no | score level: recomputed under W0 and W1 on the Mac |  | 0.00 | 0.00 |
| 1 | probability means tsr_mean and hybrid, variants M1, M3 | anchor statistic | score level: recomputed under W0 and W1 on the Mac |  | 4.91 | 10.20 |
| 1 | capture-day rules CDR and CDR-RO (all models) | selection only | score level: recomputed under W0 and W1 on the Mac |  | 0.00 | 0.00 |
| 1 | within-batch check, M0 (thermal, RGB, physics; ten fruit partitions) | no | recomputed under W0 and W1 on the Mac (CPU, scikit-learn 1.9.1) | 0.00 |  |  |
| 1 | within-batch check, M1 (thermal, RGB, physics; knock CNN M1 on the primary partition) | anchor statistic | recomputed under W0 and W1 on the Mac (CPU, scikit-learn 1.9.1); knock CNN M1_outer on the GPU host | 0.54 |  |  |
| 1 | anchor sensitivity (10/20/40 % of the anchor fruits; exploratory) | anchor statistic | recomputed under W0 and W1 on the Mac (CPU, scikit-learn 1.9.1); knock CNN part on the GPU host CPU (cnn_anchor_sens.py) |  |  |  |
| 2 | training of the round-2 networks (single-batch 3-class, LOBO and single-batch Ripe/Overripe) | no | not refitted (does not read the anchor set); the shipped fit is used under both windows (weights in results/round2/cnn) |  |  |  |
| 2 | C1 (AdaBN on the test batch's anchor knocks; = round-1 M5 for the outer split) and C2 (C1 gated) | anchor statistic | recomputed under W0 and W1 on the GPU host, CPU only from the shipped networks (round2_cnn.py) | 0.08 | 0.00 | 0.00 |
| 2 | C3 (Ripe/Overripe network, AdaBN on the test batch's endpoint knocks) | selection only | recomputed under W0 and W1 on the GPU host, CPU only from the shipped networks (round2_cnn.py) | 0.00 | 0.00 | 0.00 |
| 2 | C4 (C1 + peak/centroid/MFCC LR) and C5 (thermal + C1 + RGB), gated | anchor statistic | score level: recomputed under W0 and W1 on the Mac |  | 0.00 | 0.00 |
| 2 | single-batch (inner) classical fits | no | recomputed under W0 and W1 on the Mac (CPU, scikit-learn 1.9.1) | 0.00 |  |  |
| 2 | nested selection and the selected procedure | anchor statistic | score level: recomputed under W0 and W1 on the Mac |  | 0.00 | 0.00 |
| 2 | reference CDR-RO | selection only | score level: recomputed under W0 and W1 on the Mac |  | 0.00 | 0.00 |
| 3 | D1-D4 (label-free Ripe/Overripe prior adaptation), C2, C4, nested selection, procedure | anchor statistic | score level: recomputed under W0 and W1 on the Mac |  | 0.00 | 0.00 |
| 3 | reference CDR-RO | selection only | score level: recomputed under W0 and W1 on the Mac |  | 0.00 | 0.00 |
| 4 | K1-K5 (fruit-specific baseline knock CNNs; LOBO and primary partition) | anchor statistic | refitted under W0 and W1 on the GPU host (RTX 3090 Ti, CNN_DEVICE=cuda, deterministic cuDNN, TF32 off); 40 fits per window | 0.92 | 10.92 | 12.43 |
| 4 | K6 (shuffled-baseline control) | anchor statistic | refitted under W0 and W1 on the GPU host (RTX 3090 Ti, CNN_DEVICE=cuda, deterministic cuDNN, TF32 off); 8 fits per window | 0.92 | 4.49 | 0.44 |
| 4 | L1-L5 and T1 (feature-level comparators, elapsed-time reference) | selection only | recomputed under W0 and W1 on the Mac (CPU, scikit-learn 1.9.1) | 0.00 | 0.00 | 0.00 |
| 4 | references CDR-RO (LOBO and primary partition) on the 104 sessions | selection only | score level: recomputed under W0 and W1 on the Mac |  | 0.00 | 0.00 |
| 4 | reference M1-RO (gated round-1 M1) | anchor statistic | score level: recomputed under W0 and W1 on the Mac |  | 0.91 | 8.13 |
| 5 | frozen probes A1-A6, A1w, vision probes, F3 and the probability means F1, F2, F4, F5 | selection only | recomputed under W0 and W1 on the GPU host, CPU only (round5.py fit) | 0.00 | 0.00 | 0.00 |
| 5 | A1c, A1p, A1b (same-fruit intake embedding) | selection only | recomputed under W0 and W1 on the GPU host, CPU only (round5.py fit) | 0.00 | 0.00 | 0.00 |
| 5 | A1s (donor-baseline control) | anchor statistic | recomputed under W0 and W1 on the GPU host, CPU only (round5.py fit) | 0.74 | 0.90 | 0.00 |
| 5 | A1ft (BEATs fine-tuning) | selection only | not refitted: index sets recomputed under W0 and W1 on the GPU host and found identical; shipped GPU fit used |  | 0.00 | 0.00 |
| 5 | batch decodability of the frozen embeddings on intake units | anchor statistic | recomputed under W0 and W1 on the GPU host, CPU only (round5.py diagnose) |  |  |  |
| 5 | references K1 (round-4 current-knock CNN) and M1-RO | anchor statistic | score level: recomputed under W0 and W1 on the Mac |  | 4.62 | 12.43 |
| 5 | reference CDR-RO | selection only | score level: recomputed under W0 and W1 on the Mac |  | 0.00 | 0.00 |
| 6 | refitted probes, endpoint rows (A1, A5, DINO probes, F3, F1) and the median-centred rules | selection only | recomputed under W0 and W1 on the GPU host, CPU only (round5.py fit6) | 6.7e-16 | 0.00 | 0.00 |
| 6 | R6 (anchored F3) and A1-anch, A5-anch, F1-anch | anchor statistic | recomputed under W0 and W1 on the GPU host, CPU only (fit6: scores of the intake sessions) and score level on the Mac | 1.6e-15 | 1.04 | 0.00 |
| 6 | references CDR-RO (unchanged) and K1 (round-4 refit) | anchor statistic | score level: recomputed under W0 and W1 on the Mac |  | 4.62 | 12.43 |
| 6 | reference CDR-RO | selection only | score level: recomputed under W0 and W1 on the Mac |  | 0.00 | 0.00 |
| 7 | R7, R7-ce, R7-A, R7-noRGB (intake-centred blocks) | anchor statistic | recomputed under W0 and W1 on the GPU host, CPU only (round7.py fit7) | 3.20 | 1.00 | 0.00 |
| 7 | R7-nc (ranking head without centring) | selection only | recomputed under W0 and W1 on the GPU host, CPU only (round7.py fit7) | 6.9e-18 | 0.00 | 0.00 |
| 7 | batch decodability of the F3 blocks on intake sessions, before and after centring | anchor statistic | recomputed under W0 and W1 on the GPU host, CPU only (round7.py fit7) |  |  |  |
| 7 | references F3 and CDR-RO | selection only | score level: recomputed under W0 and W1 on the Mac |  | 0.00 | 0.00 |
| 7 | references R6 (anchored F3) and K1 | anchor statistic | score level: recomputed under W0 and W1 on the Mac |  | 4.62 | 12.43 |

Empty cells: no session-probability table or no pooled endpoint score exists for that family. Points worth stating explicitly:

- **Complement trap.** Rounds 1–3 scored `~anchor`, round-2 C3 adapted BatchNorm on the knocks of `~anchor`, and round 3 ran its prior adaptation over `~anchor`. All now use the three-way status; with it, the C3 reference knocks and the round-3 endpoint sets are the same under W0 and W1. Rounds 4–7 select `non-intake sessions of fruits with a baseline`; a fruit with an uncertain-date session has no intake session and therefore no baseline, so those sets never contain an uncertain session (asserted at run time in `round4.recordings` and `paired_cnn.py`).
- **Round 4 does depend on the anchor set**, unlike what the plan expected ("check that no pair changes"): no training knock, test knock or pair changes, but the input normalization constants of `paired_cnn.py` are computed over the endpoint *and intake* knocks of the training fruits, and the K6 donor assignment is drawn over the fruits with a baseline. All 48 round-4 networks were therefore refitted under both windows (the five LOBO fits that hold out the Overmature batch, K1–K5, are bit-identical under W0 and W1, as they must be).
- **A1ft** (BEATs fine-tuning) was not refitted: its training and test knock index sets under W0 and W1 are identical for all 8 jobs (`host_fits/W*/round5/a1ft_index_sets.json`; identical = True).
- **M0, M2, M6** and every unanchored classical variant read no anchor statistic. M2 and M6 standardize on *all* verified knocks or captures of a batch, which include the uncertain-date captures; these are not anchor statistics and were left as registered.

## 5. Primary contrasts of every round

Difference in pooled endpoint macro-F1 (Ripe/Overripe), percentage points, candidate minus reference, with the fruit-cluster bootstrap 95% interval of the round scripts (2,000 resamples, seed 42). *registered* = v2.3.2 as shipped; *W0* and *W1* = same code, same platform, same run (knock CNNs on the GPU, see section 7). Decision = the registered decision rule of that round.

| round | contrast | registered | W0 | W1 | W1 − W0 | W0 − registered | Holm p (reg / W0 / W1) | decision (reg / W0 / W1) |
|---|---|---|---|---|---|---|---|---|
| 1 | PA1: sound_cnn/M1 − sound_cnn/M0 | -2.8 [-10.7, +4.9] | -11.7 [-21.5, -1.8] | -10.4 [-20.0, -0.4] | +1.32 | -8.94 | 1.000 / 0.062 / 0.119 | not beneficial / not beneficial / not beneficial |
| 1 | PA2: tsr_mean/M1 − tsr_mean/M0 | -2.4 [-11.1, +5.6] | -3.9 [-12.6, +4.3] | -4.0 [-13.1, +4.3] | -0.06 | -1.53 | 1.000 / 0.738 / 0.723 | not beneficial / not beneficial / not beneficial |
| 1 | PC1: physics/M1 − sound_cnn/M0 | -4.2 [-16.0, +8.6] | -4.2 [-16.0, +8.6] | -2.2 [-13.6, +10.0] | +2.00 | +0.00 | 1.000 / 0.738 / 0.771 | not beneficial / not beneficial / not beneficial |
| 2 | R2-1: procedure − CDR_RO | +2.3 [-6.3, +11.7] | +2.3 [-6.3, +11.7] | +2.3 [-6.3, +11.7] | +0.00 | +0.00 | 0.936 / 0.936 / 0.936 | not beneficial / not beneficial / not beneficial |
| 2 | R2-2: procedure − M5 | +2.8 [-4.7, +10.2] | +2.8 [-4.7, +10.2] | +2.8 [-4.7, +10.2] | +0.00 | +0.00 | 0.936 / 0.936 / 0.936 | not beneficial / not beneficial / not beneficial |
| 3 | R3-1: procedure − CDR_RO | -10.0 [-20.5, +0.9] | -10.0 [-20.5, +0.9] | -10.0 [-20.5, +0.9] | +0.00 | +0.00 | 0.096 / 0.096 / 0.096 | not beneficial / not beneficial / not beneficial |
| 3 | R3-2: procedure − round2_procedure | -12.3 [-20.2, -5.5] | -12.3 [-20.2, -5.5] | -12.3 [-20.2, -5.5] | +0.00 | +0.00 | 0.001 / 0.001 / 0.001 | not beneficial / not beneficial / not beneficial |
| 4 | P1: K4 − K1 | -2.0 [-12.9, +9.5] | -11.5 [-22.1, -1.4] | -7.9 [-18.1, +2.4] | +3.57 | -9.52 | 0.776 / 0.068 / 0.214 | not beneficial / not beneficial / not beneficial |
| 4 | P2: K4 − CDR_RO | -11.3 [-22.2, -1.1] | -8.4 [-19.8, +2.3] | -9.4 [-21.2, +2.2] | -1.05 | +2.91 | 0.060 / 0.130 / 0.214 | not beneficial / not beneficial / not beneficial |
| 5 | Q1: A1 − CDR_RO | -1.1 [-12.3, +9.9] | -1.1 [-12.3, +9.9] | -1.1 [-12.3, +9.9] | +0.00 | +0.00 | 0.872 / 0.872 / 0.872 | not beneficial / not beneficial / not beneficial |
| 5 | Q2: F1 − CDR_RO | +7.0 [-2.6, +16.8] | +7.0 [-2.6, +16.8] | +7.0 [-2.6, +16.8] | +0.00 | +0.00 | 0.337 / 0.337 / 0.337 | not beneficial / not beneficial / not beneficial |
| 6 | R6: R6 − CDR_RO | +9.9 [-1.1, +20.2] | +9.9 [-1.1, +20.2] | +9.9 [-0.7, +20.2] | +0.02 | +0.00 | 0.077 / 0.077 / 0.076 | not beneficial / not beneficial / not beneficial |
| 7 | R7: R7 − CDR_RO | +1.0 [-10.7, +11.7] | +1.0 [-10.7, +11.7] | +1.0 [-10.7, +11.7] | +0.00 | +0.00 | 0.865 / 0.865 / 0.865 | not beneficial / not beneficial / not beneficial |

- Registered decisions changed by the window (W1 versus W0): **0**; W1 versus the registered results: **0**. Every primary contrast stays "not beneficial".
- Primary contrasts that move by 1 pp or more between W0 and W1: PA1 (+1.32 pp), PC1 (+2.00 pp), P1 (+3.57 pp), P2 (-1.05 pp). Largest move: 3.57 pp.
- W0 reproduces the registered contrast exactly wherever no knock CNN was retrained (PC1, rounds 2, 3, 5, 6, 7: W0 − registered = 0.00). Where a knock CNN was retrained on the GPU (PA1, PA2 through M1; P1, P2 through K1 and K4) W0 differs from the registered CPU fit by more than W1 differs from W0 (columns *W0 − registered* and *W1 − W0*).
- PA1 under the GPU refit is more negative than registered and its interval excludes zero under both windows (W0 -11.7 [-21.5, -1.8], W1 -10.4 [-20.0, -0.4]; registered -2.8 [-10.7, +4.9]); the Holm-adjusted p stays above 0.05 and the direction is against anchored standardization, so the decision is unchanged.

Endpoint predictions that change between W1 and W0 (LOBO, the split of every primary contrast; `endpoint_prediction_changes.csv`, which also lists the sessions):

| round | arm | endpoint_sessions | changed | by_batch | W0_correct_of_changed | W1_correct_of_changed |
|---|---|---|---|---|---|---|
| 1 | knock CNN M0 | 106 | 0 |  | 0 | 0 |
| 1 | knock CNN M1 | 106 | 14 | Immature 9, Mature 5 | 2 | 8 |
| 1 | knock CNN M2 | 106 | 0 |  | 0 | 0 |
| 1 | knock CNN M3 | 106 | 2 | Immature 1, Overmature 1 | 0 | 0 |
| 1 | knock CNN M4 | 106 | 0 |  | 0 | 0 |
| 1 | knock CNN M5 | 106 | 0 |  | 0 | 0 |
| 1 | knock CNN M6 | 106 | 0 |  | 0 | 0 |
| 4 | round-4 current | 104 | 15 | Immature 9, Mature 6 | 10 | 5 |
| 4 | round-4 baseline | 104 | 15 | Immature 7, Mature 8 | 13 | 2 |
| 4 | round-4 concat | 104 | 5 | Immature 2, Mature 3 | 3 | 2 |
| 4 | round-4 paired | 104 | 7 | Immature 3, Mature 4 | 4 | 3 |
| 4 | round-4 change | 104 | 10 | Immature 3, Mature 7 | 8 | 2 |
| 4 | round-4 shuffle | 104 | 28 | Immature 16, Mature 11, Overmature 1 | 13 | 15 |
| 6 | R6 | 104 | 2 | Mature 2 | 1 | 1 |
| 6 | A1-anch | 104 | 0 |  | 0 | 0 |
| 6 | A5-anch | 104 | 0 |  | 0 | 0 |
| 6 | F1-anch | 104 | 1 | Mature 1 | 1 | 0 |
| 7 | R7 | 104 | 0 |  | 0 | 0 |
| 7 | R7-nc | 104 | 0 |  | 0 | 0 |
| 7 | R7-ce | 104 | 1 | Immature 1 | 0 | 1 |
| 7 | R7-A | 104 | 0 |  | 0 | 0 |
| 7 | R7-noRGB | 104 | 0 |  | 0 | 0 |

## 6. Wording conditions (rounds 4–7)

| round | condition | registered | W0 | W1 | changed_W1_vs_W0 | changed_W1_vs_registered |
|---|---|---|---|---|---|---|
| 4 | fruit_specific_condition_met | False | False | False | False | False |
| 5 | fine_tuning_helps | True | True | True | False | False |
| 5 | transfers_better_than_task_cnn | False | False | False | False | False |
| 5 | within_fruit_change | False | False | False | False | False |
| 6 | primary_beneficial | False | False | False | False | False |
| 6 | shift_correction_recovers_overmature | False | False | False | False | False |
| 7 | components_not_separable_at_n104 | True | True | True | False | False |
| 7 | intake_centring_is_the_active_component | False | False | False | False | False |
| 7 | primary_beneficial | False | False | False | False | False |
| 7 | ranking_head_is_the_active_component | False | False | False | False | False |
| 7 | threshold_transfers_without_post_hoc_shift | False | False | False | False | False |
| 7 | within_batch_ranking_training_does_not_cost_ranking | False | False | False | False | False |

Wording conditions changed by the window: 0; against the registered results: 0. The round-7 conditions are unchanged.

## 7. What moved, by round (pooled endpoint macro-F1 of every arm)

| round | arms | changed_W1_vs_W0 | max_abs_change_W1_vs_W0_pp | differ_W0_vs_registered | max_abs_W0_vs_registered_pp |
|---|---|---|---|---|---|
| 1 | 70 | 18 | 5.87 | 3 | 10.20 |
| 2 | 8 | 0 | 0.00 | 0 | 0.00 |
| 3 | 9 | 0 | 0.00 | 0 | 0.00 |
| 4 | 33 | 12 | 10.92 | 13 | 12.43 |
| 5 | 60 | 6 | 4.62 | 4 | 12.43 |
| 6 | 17 | 3 | 4.62 | 1 | 12.43 |
| 7 | 12 | 4 | 4.62 | 1 | 12.43 |

Arms whose pooled endpoint score changes between W0 and W1 (references that reappear in later rounds listed once):

| round | arm | value_registered | value_W0 | value_W1 | delta_W1_minus_W0_pp | delta_W0_minus_registered_pp |
|---|---|---|---|---|---|---|
| 1 | hybrid/M1 | 0.470 | 0.368 | 0.417 | 4.908 | -10.197 |
| 1 | phys_fdom/M1 | 0.241 | 0.241 | 0.258 | 1.667 | 0.000 |
| 1 | phys_fdom/M3 | 0.264 | 0.264 | 0.256 | -0.749 | 0.000 |
| 1 | phys_pcm/M1 | 0.488 | 0.488 | 0.509 | 2.042 | 0.000 |
| 1 | phys_pcm/M3 | 0.611 | 0.611 | 0.605 | -0.587 | 0.000 |
| 1 | phys_weight/M1 | 0.404 | 0.404 | 0.399 | -0.468 | 0.000 |
| 1 | physics/M1 | 0.422 | 0.422 | 0.442 | 2.000 | 0.000 |
| 1 | physics/M3 | 0.478 | 0.478 | 0.420 | -5.832 | 0.000 |
| 1 | rgb/M1 | 0.413 | 0.413 | 0.403 | -0.918 | 0.000 |
| 1 | rgb/M3 | 0.366 | 0.366 | 0.364 | -0.188 | 0.000 |
| 1 | sound_cnn/M1 | 0.436 | 0.346 | 0.360 | 1.323 | -8.941 |
| 1 | sound_cnn/M3 | 0.388 | 0.388 | 0.383 | -0.430 | 0.000 |
| 1 | sound_lr/M1 | 0.487 | 0.487 | 0.499 | 1.213 | 0.000 |
| 1 | sound_lr/M3 | 0.491 | 0.491 | 0.510 | 1.815 | 0.000 |
| 1 | thermal/M1 | 0.255 | 0.255 | 0.252 | -0.256 | 0.000 |
| 1 | thermal/M3 | 0.249 | 0.249 | 0.190 | -5.868 | 0.000 |
| 1 | tsr_mean/M1 | 0.391 | 0.376 | 0.376 | -0.060 | -1.530 |
| 1 | tsr_mean/M3 | 0.310 | 0.310 | 0.284 | -2.544 | 0.000 |
| 4 | lobo:K1 | 0.567 | 0.692 | 0.645 | -4.618 | 12.430 |
| 4 | lobo:K2 | 0.541 | 0.634 | 0.525 | -10.919 | 9.377 |
| 4 | lobo:K3 | 0.538 | 0.582 | 0.571 | -1.065 | 4.338 |
| 4 | lobo:K4 | 0.548 | 0.577 | 0.566 | -1.046 | 2.907 |
| 4 | lobo:K5 | 0.642 | 0.596 | 0.538 | -5.771 | -4.554 |
| 4 | lobo:K6 | 0.585 | 0.590 | 0.635 | 4.487 | 0.442 |
| 4 | lobo:M1_RO | 0.626 | 0.545 | 0.537 | -0.769 | -8.127 |
| 4 | p0:K1 | 0.764 | 0.745 | 0.765 | 1.959 | -1.825 |
| 4 | p0:K2 | 0.726 | 0.767 | 0.737 | -2.963 | 4.128 |
| 4 | p0:K4 | 0.786 | 0.786 | 0.796 | 1.019 | 0.000 |
| 4 | p0:K6 | 0.806 | 0.807 | 0.776 | -3.020 | 0.065 |
| 4 | p0:M1_RO | 0.755 | 0.753 | 0.744 | -0.908 | -0.149 |
| 5 | lobo:A1s | 0.552 | 0.552 | 0.561 | 0.895 | 0.000 |
| 5 | p0:A1s | 0.711 | 0.711 | 0.706 | -0.522 | 0.000 |
| 6 | lobo:F1-anch | 0.727 | 0.727 | 0.717 | -1.041 | 0.000 |
| 6 | lobo:R6 | 0.759 | 0.759 | 0.760 | 0.018 | 0.000 |
| 7 | lobo:R7-ce | 0.750 | 0.750 | 0.760 | 0.969 | 0.000 |
| 7 | p0:R7-ce | 0.854 | 0.854 | 0.864 | 0.999 | 0.000 |

- Rounds 2 and 3: the AdaBN probabilities of the Overmature batch change (max |difference| 0.077), 4 inner selection scores change, the selected candidates are the same (True), and 0 of 68 endpoint score rows of rounds 2–3 change.
- All-session score rows (round-1 scopes `all_model_scored` and `all_capture_day_anchors`, round-2 `all_268`) are computed on the 255 sessions with a known status under W1, so they are not comparable row by row with W0.
- Round 6: R6 0.7594 → 0.7596 (the three logit shifts change because 13 intake sessions leave the Overmature mean; one Mature endpoint prediction changes). Round 7: R7 0.6700 → 0.6700 (no endpoint prediction of R7 changes); R7-ce changes by +0.97 pp.
- Batch decodability on intake units (`batch_decodability_by_window.csv`): round-5 embeddings change by at most 0.035 in balanced accuracy; the F3 blocks stay perfectly decodable before centring (1.000) and at 0.006 after centring (W0 0.000).
- Full tables: `scores_by_window.csv` (every score row), `probability_diff_by_arm.csv`, and the complete round outputs in `W0/` and `W1/`.

## 8. Platforms and controls

- **Knock-CNN refits** (round-1 M1: 3 LOBO + 5 primary-partition fits; round-4 K1–K6: 18 LOBO + 30 primary-partition fits; per window): GPU host, NVIDIA GeForce RTX 3090 Ti, 595.99.02; python 3.12.16 | torch 2.8.0+cu128 | cuda 12.8 | cudnn 91002 | scikit-learn 1.9.1 | numpy 2.5.4 | pandas 3.1.0 | scipy 1.18.1 | pyarrow 26.0.0; `CNN_DEVICE=cuda`, deterministic cuDNN, TF32 off, one fit at a time. The registered fits were CPU fits on the Mac (torch 2.14.1).
- **Re-application of shipped networks** (round-1 M3/M4/M5/M6, round-2 AdaBN, M1 anchor sensitivity) and the **embedding probes** (round-5 `fit` and `diagnose`, round-6 `fit6`, round-7 `fit7`): same host, CPU only, 4 threads, the frozen round-5 embeddings in `~/durian_r5/emb`.
- **Classical models and all scoring**: Mac, conda env `durian` (scikit-learn 1.9.1, pandas 3.1.0), `OMP_NUM_THREADS=4`, via `run_window.sh`.
- **Inputs of the knock CNN on the host verified before any fit** (`controls/verify_sound_inputs.json`): knock table byte-identical to the package; recording labels, exclusion list and folds equal to the package; the shipped networks re-applied to the host's log-mel array reproduce the shipped knock probabilities (max |difference| 9.8e-06 over 11 networks).
- **The switches leave the registered analysis unchanged**: W0 with the shipped CNN/probe inputs, run through the patched scripts, reproduces all 57 shipped tables of rounds 1–7 and the 7 audit JSON files exactly (`controls/W0_shipped_inputs_compare.log`, max |difference| 0). On the host CPU the original and the patched `cnn_common.py` and `paired_cnn.py` give bit-identical knock probabilities in the default environment (`controls/default_path_cpu_check.json`).
- **GPU determinism**: the same fit run twice on the host with `CNN_DEVICE=cuda` (M1_lobo_Immature, K4_paired_lobo_Overmature) is bit-identical (True; `controls/gpu_determinism_check.json`).
- **Shipped `run_all.sh` ANCHOR block with the patched scripts** (default window): v21, round2–round7, S24–S29 and the protocol tables regenerated and compared with the shipped files, 68 tables reported identical (`controls/run_all_ANCHOR_stage_patched_scripts.log`, `controls/run_all_ANCHOR_stage_tail.log`; the block was run on its own, with the outputs of stages 1–4 copied from `results/`, see DEVIATIONS.md).
- **W0 against the registered results, by platform** (`probability_diff_by_arm.csv`): classical models on the Mac max |difference| 0.0e+00; embedding probes on the host 0.0e+00; re-applied shipped networks on the host CPU 8.3e-07; retrained knock CNNs (GPU versus registered CPU) up to 0.96 in knock probability, i.e. a different fit (section 5, column *W0 − registered*).
- **Clean rerun.** Host: all fits of both windows were rerun with the final code into an empty directory; 211 output files compared with the first run: 196 byte-identical, 15 differs (log/timing text) (`controls/clean_rerun_host_compare.csv`). Mac: `run_anchor_window.sh` regenerated every table of this directory from the host fits into an empty directory; all identical (`controls/clean_rerun_mac_compare.log`).

## 9. Exploratory addition (not in the plan): seed replicates of the retrained knock CNNs

The round-4 networks change under W1 only through their two input normalization constants: lobo:Immature: mean -30.74540 → -30.66175, SD 15.41629 → 15.41759; lobo:Mature: mean -27.97135 → -27.57416, SD 16.70195 → 16.79698; lobo:Overmature: mean -28.58616 → -28.58616, SD 17.13125 → 17.13125. To see how such a refit compares with ordinary refit variability, M1, K1 and K4 (LOBO) were refitted with seeds 43–46 under both windows (seed 42 = main run); pooled endpoint macro-F1 and the three contrasts, in pp (`seed_control.csv`, `seed_control_summary.csv`; point estimates only, no interval):

| quantity | n_seeds | W0_seed42 | W0_mean | W0_sd | W0_min | W0_max | W1_seed42 | W1_mean | W1_sd | W1_min | W1_max | W1_minus_W0_seed42 | W1_minus_W0_mean | W1_minus_W0_sd | W1_minus_W0_min | W1_minus_W0_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| macro-F1 M1 | 5 | 34.6 | 42.6 | 5.4 | 34.6 | 48.8 | 36.0 | 38.8 | 3.2 | 36.0 | 44.3 | 1.3 | -3.8 | 3.5 | -7.5 | 1.3 |
| macro-F1 K1 | 5 | 69.2 | 67.5 | 7.3 | 56.5 | 75.9 | 64.5 | 66.3 | 4.9 | 58.9 | 72.1 | -4.6 | -1.2 | 3.9 | -4.6 | 3.6 |
| macro-F1 K4 | 5 | 57.7 | 59.0 | 1.6 | 57.6 | 61.5 | 56.6 | 58.9 | 2.4 | 56.5 | 62.4 | -1.0 | -0.1 | 3.4 | -5.0 | 3.9 |
| PA1 | 5 | -11.7 | -3.8 | 5.4 | -11.7 | 2.4 | -10.4 | -7.6 | 3.2 | -10.4 | -2.1 | 1.3 | -3.8 | 3.5 | -7.5 | 1.3 |
| P1 | 5 | -11.5 | -8.5 | 7.6 | -16.3 | 2.1 | -7.9 | -7.4 | 6.5 | -13.0 | 3.5 | 3.6 | 1.1 | 5.6 | -8.6 | 5.7 |
| P2 | 5 | -8.4 | -7.1 | 1.6 | -8.4 | -4.5 | -9.4 | -7.2 | 2.4 | -9.5 | -3.6 | -1.0 | -0.1 | 3.4 | -5.0 | 3.9 |

Size of that input change: the mean moves by 0.0000 to 0.0238 training SD (0 where the Overmature batch is held out). Scope of this control: 5 seeds (42-46) x 2 windows x 3 arms x 3 LOBO fits; seeds 43-46 are 72 extra fits. Every seed is reported; none was selected or dropped. It was added after the W0/W1 tables had been seen, so it is exploratory and does not replace the planned seed-42 comparison to which the wording rule is applied.

Read literally: across five seeds the between-seed SD under W0 is PA1 5.4 pp, P1 7.6 pp, P2 1.6 pp; the mean W1 − W0 difference over the same seeds is PA1 -3.8 pp (range -7.5 to +1.3), P1 +1.1 pp (range -8.6 to +5.7), P2 -0.1 pp (range -5.0 to +3.9).

- The seed-42 moves between windows (PA1 +1.3, P1 +3.6, P2 -1.0 pp) are smaller than, or of the order of, the between-seed SD of the same contrast under one window. For these three contrasts the 1 pp threshold of the wording rule is below the refit noise.
- PA1: the seed-42 move and the five-seed mean move have opposite signs (+1.3 versus -3.8 pp, SD of the paired difference 3.5 pp, n = 5). No direction of the window effect on PA1 is claimed.
- The registered CPU values of PA1 and P1 lie inside the five-seed GPU range under W0 (PA1 -11.7 to +2.4, P1 -16.3 to +2.1 pp), so the W0 - registered gaps of section 5 are consistent with one seed's draw rather than with a platform offset; five seeds cannot exclude an offset.

## 10. Wording rule (plan RA1), applied literally

> 'Unchanged' is written only if no registered decision changes and every primary contrast moves by less than 1 pp (W1 against W0, same code, same platform, same run)

- Registered decisions changed: 0.
- Largest move of a primary contrast: 3.57 pp; contrasts moving by 1 pp or more: PA1 (round 1; registered -2.8, W0 -11.7, W1 -10.4 pp), PC1 (round 1; registered -4.2, W0 -4.2, W1 -2.2 pp), P1 (round 4; registered -2.0, W0 -11.5, W1 -7.9 pp), P2 (round 4; registered -11.3, W0 -8.4, W1 -9.4 pp).
- **Outcome: "unchanged" may NOT be written.** The second condition fails. The W1 figures are to be given in the main text beside the registered ones and the changed items named: PA1, PC1, P1, P2. What can be written: no registered decision and no wording condition changes; anchor counts 162 → 149 (Overmature 49 → 36), 13 sessions isolated as uncertain; the endpoint populations (106 and 104 sessions) and CDR-RO are identical; the primary contrasts of rounds 2, 3, 5 and 7 are identical and that of round 6 moves by +0.02 pp.

## 11. Limitations

- The date conflict is isolated, not resolved: whether the 13 fruits were captured on the harvest day with a wrong logged date, or before a later logged harvest, cannot be told from the deposit. W1 treats them as unusable for anchoring and for endpoint scoring; their Unripe label is kept and they stay in three-class training sets.
- W0 and W1 were compared on the same platform, but for the knock CNNs that platform (GPU) is not the registered one (CPU). The registered and W0 values of PA1, PA2, P1 and P2 differ by a refit, and that difference is larger than the window effect; a knock-CNN contrast on about 105 endpoint sessions is not stable to refitting at the 1 pp level the wording rule uses.
- A retrained network responds to any perturbation of its inputs; for round 4 the only input change under W1 is in the two normalization constants (section 9 gives its size). Whether the W1 − W0 differences of K1–K6 reflect that change or refit sensitivity cannot be separated at seed 42 alone; the seed replicates (section 9) are exploratory and small (five seeds, LOBO fits of three arms, no interval).
- Under W1 the Overmature batch has 36 instead of 49 anchor fruits; anchor statistics of that batch are estimated from fewer captures. The anchor-sensitivity draws (10/20/40 %) are drawn among the remaining anchor fruits and are not comparable draw by draw with W0.
- A1ft was not refitted (identical index sets); M0, M2 and the round-2 networks were not refitted (no anchor input); their registered CPU fits are used under both windows.
- Intervals are the fruit-cluster bootstrap intervals of the round scripts (2,000 resamples, seed 42); no new multiplicity adjustment was made for the sensitivity analysis.
