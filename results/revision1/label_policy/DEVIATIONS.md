# RA3 (label policy) — deviations from and additions to `docs/ANALYSIS_PLAN_revision1.md`

Written 30 November 2026 with the results; addition E appended later the same day. Nothing planned was dropped: parts (a), (b) and (c) were run at the stated depth
(10 partitions × 3 sets × 4 cells; CDR-RO, F3 and R6 refitted without each set and scored with and without it; 20 draws per set).

## Departures and choices the plan left open

1. **Platform of the knock CNN.** As planned, all ten partitions use GPU refits (RTX 3090 Ti, torch 2.14.1+cu130, the environment of the
   shipped ten-partition fits; the refits with the unchanged exclusion list are bit-identical to `intermediate_v14/cnn`). The CPU fit of p0
   is reported beside them from the shipped files (`intermediate_v14/cnn_cpu_p0`, `results/v20/cnn`); it was not refitted. The control draws
   (c) and the batch-held-out refits (b) are GPU fits as well; the shipped M0 network behind the registered CDR-RO is a CPU fit. Its GPU
   refit with the unchanged training set gives CDR-RO = 0.692 instead of 0.661 (16 of 104 gated predictions differ), so every retrained
   batch-held-out contrast is given against the GPU refit, with the registered CPU reference beside it in the two cells where it exists.
   No CPU fit was made for any retrained batch-held-out network.
2. **Position of the questionable-set result among the control draws (c).** Reported against the GPU value of the primary partition (same
   platform as the draws) and, beside it, against the shipped CPU value; the counts agree for all three sets.
3. **Pool of the control draws.** The plan fixes the matching (batch × class) and the seeds. The pool was taken as every session not in
   the set being matched (the generalisation of the shipped `control_prepare`); a draw for a smaller set may therefore contain sessions of
   a stricter set. The same seeds 1001–1020 are used for each of the three sets.
4. **"Corrected resampled interval" when sessions are removed from scoring.** Fold differences are fold macro-F1 values on the sessions
   scored in that fold; n_test/n_train is kept at 0.25 as in the main text.
5. **Bootstrap.** The fruit-cluster bootstrap of one partition is computed from per-fruit counts with the resamples of
   `stats4.fruit_bootstrap`; it reproduces `results/v20/comparisons.csv` to 1.5e-14.
6. **R6 and the anchor set.** As the plan states, the registered anchor rule (W0) is kept: the intake sessions that define the anchored
   shift are unchanged, although 16 of them belong to the third set (1 to the second). The shift is recomputed from the refitted F3.
7. **Third set for F3/R6.** The 15 sessions added by the third set are labelled Unripe and are not endpoint sessions, so they are neither
   F3 training rows nor scored: F3 and R6 under the third set are identical to the second set by construction (not a fitting shortcut:
   both were fitted). CDR-RO differs because its three-class network trains on Unripe recordings.
8. **What is shipped.** Knock-CNN predictions are shipped as recording-level probabilities (`cnn_recording_probs.parquet`, mean over the
   knocks of each recording, the first aggregation step of the package) instead of 692 knock-level arrays (about 130 MB); the knock-level
   arrays stay on the GPU host (`~/durian_rev1/label/kit_cnn/out`). Session probabilities computed from the recording-level file equal
   those computed from the shipped knock-level arrays (max |diff| 0 for the 50 unchanged fits).
9. **`run_all.sh`.** One guarded block (`REV1_LABEL=1`, default off) calls `src/revision1/label_policy/run_label_policy.sh`; the default
   behaviour of `run_all.sh` is unchanged. No other shipped file was modified.

## Additions (not in the plan; decided after planned results had been seen)

A. **Matched random-removal controls for the batch-held-out arms** (`lobo_control_draws.csv`, `lobo_control_summary.csv`; 180 knock-CNN
   fits and 180 F3 fits). Decided after part (b) showed that CDR-RO falls from 0.692 to 0.569 / 0.590 / 0.439 when refitted without the
   sets, in order to separate a label-policy effect from the instability of the reference under any change of its training set. The plan
   asks for controls on the primary partition only; that part is unchanged.
B. **Effect of retraining on the same scored sessions** (`retraining_effect.csv`): (fusion − sound) retrained minus score-only per
   partition, because the reviewer's statement concerns the *increase* produced by retraining.
C. **Second manifest** (`across_partitions.csv`, `p0cpu_p1to9_gpu`): the ten-partition summary with the CPU fit of p0, i.e. the manifest
   of the main text; the wording rule gives the same outcome.
D. **`R6 − F3`** rows in `lobo_contrasts.csv` (the effect of the anchored shift under each policy); not interpreted in the summary.

E. **Seed variability of the batch-held-out knock CNN** (added 30 November 2026, **requested by the lead after the planned results and
   additions A–D had been seen**; it also bears on Reviewer 1, comment 3). The M0 network behind CDR-RO refitted on the GPU with seeds 1–5
   in addition to the shipped seed 42, with the unchanged training set and with each of the three sets removed from training (60 fits);
   tables `lobo_seed_scores.csv`, `lobo_seed_contrasts.csv`, `lobo_seed_summary.csv`, `lobo_seed_fall.csv`, `lobo_seed_agreement.csv`;
   section 5b of the summary. For this, `cnn_label.py` received a `CNN_SEED` switch (default 42) and `cnn_pack.py` an optional seed
   column (`CNN_PACK_SEED`); with the default the script is bit-identical to the version that produced every other fit (15 fits refitted
   with the switch unset and 3 with `CNN_SEED=42`: max |diff| 0, `cnn_seed_check.json`; the earlier version is kept on the host as
   `cnn_label_v1.py`). No other result was changed: all 13 earlier tables regenerate identically. The verdict criterion of section 5b
   ("yes" only if every seed shows a fall and the mean fall is at least twice the seed SD of the unchanged network) was chosen after
   the seed results had been seen. Six seeds describe the spread only roughly; seed variability of the ten-partition fits, of the control
   draws and of the other models was not examined.

## Incidents

- The first GPU job stopped before any CNN fit because of an error in my own input check (a chained comparison); the F3 refits of that
  job were kept and reproduced byte-identically by a second run. No fitting code was changed.
- Clean reruns: all 692 knock-CNN fits were refitted in a fresh directory on the same host and compared with the first run
  (`cnn_rerun_check.json`); the F3 refits and the 200 classical refit files were rerun and every table regenerated in a fresh directory
  (`logs/run_label_policy_refit.log.txt`).

## Not done

- **Seed variability of the knock CNN** was not part of the first delivery (every fit used the shipped seed 42). For the batch-held-out
  networks it was run afterwards at the lead's request (addition E above). It remains not done for the ten-partition fits, the control
  draws and the other models; the matched random-removal controls measure deletion variability, not seed variability.
- No CPU refit of any retrained knock CNN (item 1 above); no control draws on partitions p1–p9 (the plan asks for the primary partition).
