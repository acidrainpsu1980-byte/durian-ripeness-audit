# Changelog

## v2.6.2 — sensitivity of the timing controls to the harvest dates of 13 sessions

- `docs/ANALYSIS_PLAN_revision2b.md` and `src/revision2b/dates_sensitivity.py` (commit 914915d, tag `prereg-revision2b`): committed on
  13 December 2026 and pushed before the run. Tags are dated by the committer and give no third-party anchoring.
- Background: according to the dataset authors (personal communication, 10 December 2026) the logged harvest date of 13 Overmature-batch
  fruits imaged on 24 September 2025 is wrong (nine default-filled dates, four fallen fruits), so `days_from_recorded_harvest` = -5 is
  wrong for 13 of the 268 sessions.
- `results/revision2b/dates_sensitivity/`: the sensor-free controls and the contrasts (T+S) - T refitted with corrected dates (D1, 264
  sessions) and with the 13 sessions removed (D2, 255 sessions). The timing model scores 0.832 and 0.831 against 0.833; every interval of
  (T+S) - T includes zero in both variants. `results/revision2b/RESULTS_SUMMARY.md`, `DEVIATIONS.md`, `verification_rev2b.txt`.
- No shipped result changed; `audit/sessions.csv` keeps the logged values. `README.md`, `REPRODUCE.md`, `CITATION.cff`, `.zenodo.json`: version 2.6.2.

## v2.6.1 — round-5 embeddings for Table S39b shipped; correction of a statement in v2.6.0

- `intermediate_r5emb/`: the four frozen round-5 embeddings used by the representation-matched probes (B5b, Supplementary Table S39b) and
  their four index files (71 MB; DINOv2-base pooler for thermal, multispectral and RGB; BEATs W150 masked mean for sound), copied from the
  GPU host on 11-12 December 2026. All eight md5 sums equal those of `docs/round5/emb_md5_list.txt`.
- Verification: `R5_EMB=intermediate_r5emb bash src/revision1b/run_b5_b7.sh` refitted the B5(b) probes from these files and regenerated
  `probe_session_oof.parquet`, `probe_inner_choices.csv` and every B5-B7 table identically (`results/revision2/verification_r5emb.txt`).
- **Correction.** v2.6.0 stated in `results/revision2/DEVIATIONS.md` (C3), in this changelog and in its release notes that two transfers
  of the embeddings from the GPU host "transferred no file". That was wrong: the transfers had succeeded, and the check had looked in the
  wrong folder. `results/revision2/DEVIATIONS.md` C3 is corrected; the v2.6.0 entry below is left as released.
- `REPRODUCE.md`, `README.md`, the header comment of `src/revision1b/run_b5_b7.sh` and a dated note in
  `results/revision1b/DEVIATIONS.md` (B5, item 3) now say where the embeddings are. No code and no result file changed.
- `CITATION.cff`, `.zenodo.json`: version 2.6.1.

## v2.6.0 — second review round: within-batch date probe and masked within-date RGB contrast

- `docs/ANALYSIS_PLAN_revision2.md` (commit f5b5c68, tag `prereg-revision2`): written, committed and pushed on 11 December 2026 before the
  runs. The tag `prereg-revision1b` (commit 2b6e48a, 1 December 2026) was pushed at the same time; it had been local until then.
  Tags are dated by the committer and give no third-party anchoring.
- N1 `src/revision2/n1_within_batch_date_probe.py` -> `results/revision2/n1_within_batch_date_probe/`: the capture day is decodable
  from every feature set with the batch held fixed (Immature 5 vs 6 September 0.91-0.99; Mature 19 vs 20 September 0.74-0.93; chance 0.5).
  In the Immature batch the capture day coincides with size class and camera use; in both batches with one further day since harvest.
- N2 `src/revision2/n2_within_date_rgb_masked.py` -> `results/revision2/n2_within_date_rgb_masked/`: the within-date gain of T + RGB over T
  is retained with fruit-only and stalk-free fruit-body crops (+12.1 and +14.3 pp, 10 of 10 partitions) and not with the context alone
  (+5.1 pp, 8 of 10). `n2_posthoc_localization.py` is a tabulation added after the planned results were seen.
- `results/revision2/environment_comparison/`: the date probe with default threads differs from the shipped single-threaded tables in 4 of
  1,100 fold-level values (at most 0.061) and by at most 0.0008 in its pooled values. The comparison under PyPI wheels was not extended.
- `results/revision2/DEVIATIONS.md`: departures from the plan, including what was not done.
- Verification: `bash src/revision2/run_rev2.sh` regenerated all 11 tables identically (`results/revision2/verification_rev2.txt`). This was
  one rerun in the working tree and environment that produced the results, not a fresh copy in a new environment as for v2.4.0 and v2.5.0.
- Not included: the round-5 embeddings needed for Table S39b (two transfers from the GPU host failed on 11 December 2026).
- No file of v2.5.2 changed except `CITATION.cff`, `.zenodo.json`, `README.md`, `REPRODUCE.md` and this file (version 2.6.0; Walailak
  University affiliation now names the Informatics Innovation Center of Excellence).

## v2.5.2 — literature table S18: full-text extraction of Orkweha et al. 2025 (no code or result changes)

- `data/literature/TableS18_literature_design_extraction.csv` and its copy `audit/supplementary/TableS18_literature_design_extraction.csv`
  (Supplementary Table S18; curated input, copied unchanged by `src/audit/build_supplementary_tables.py`): the row for ref. 15,
  Orkweha et al. 2025 (RFAConv-KAN, doi:10.1016/j.atech.2025.101625), was extracted from the abstract only. It is now extracted
  from the full text: 52 'Monthong' fruits (12 immature, 40 mature, 20 cured to ripeness), 2,918 knock repetitions, three classes,
  stratified 5-fold cross-validation with splits "defined at the repetition level", 96.16 +/- 0.70% accuracy. Its fruit grouping
  is now "sample-level split stated" and its source "full text". Summary of the 21 studies: 1 states a fruit-level split, 3 state
  sample-level splits, 17 do not state the split unit; 3 full texts accessed (were 1 / 2 / 18 and 2).
- The regenerated copy is byte-identical to the input (`pd.read_csv(...).to_csv(index=False)`), as for every other row; no other
  file used by `run_all.sh` changed, so the v2.5.0 verification applies to all other tables.
- `CITATION.cff`, `.zenodo.json`, `README.md`: version 2.5.2.

## v2.5.1 — citation metadata for archiving (no code or result changes)

- `CITATION.cff`: authors, affiliations and ORCID iDs filled in (were `[TODO]`); version 2.5.1, release date 2026-12-04.
- `.zenodo.json`: updated from v1.9.1 to this release (title, creators with ORCID iDs, description, keywords), so that Zenodo
  archives the release with a DOI. Zenodo reads `.zenodo.json` in preference to `CITATION.cff`.
- `README.md`: version line. Code, data, intermediate files and results are unchanged from v2.5.0 (`git diff v2.5.0 v2.5.1`
  touches only these four files), so the v2.5.0 verification (406 of 406 table comparisons identical) applies.

## v2.5.0 — revision 1b for *Digital* (Reviewer 5 analyses B1-B7)

Seven post hoc analyses requested by Reviewer 5, specified in `docs/ANALYSIS_PLAN_revision1b.md` before any of them was fitted or
scored (commit 2b6e48a; annotated tag `prereg-revision1b`, 1 Dec 2026 08:38 +0700). The tag `prereg-revision1b` is **local and
unpublished**: it was not pushed before the analyses were run, so, as for `prereg-revision1`, the plan is time-stamped only by this
repository's history. Results are in `results/revision1b/` (RESULTS_SUMMARY_B1-B4.md, SUMMARY_pipeline.md for B5-B7, DEVIATIONS.md for
both) and are regenerated and compared with the shipped files by the new optional stage `REV1B=1` of `run_all.sh`
(`src/revision1b/run_rev1b.sh` for B1-B4, `src/revision1b/run_b5_b7.sh` for B5-B7; `REV1B_REFIT=1` also refits the B3 within-batch
classical candidates and the B5a/B6a models).

- **B1, metadata-only negative controls** (`b1_metadata.py`; Supplementary Table S35, control rows of main Tables 5-6): capture date,
  days since harvest, session order and their combinations, three-class and two-class tasks, procedure minus control.
- **B2, sensor information beyond acquisition timing** (`b2_beyond_timing.py`, `b2_lodo.py`, `b2_date_probe.py`; Table S36, main
  Table 6): nested timing model T versus T + sensor, leave-one-capture-date-out, within-date contrasts and a date probe.
- **B3, Ripe versus Overripe within batch** (`b3_fits.py`, `b3_evaluate.py`; new main Table 7, Table S37).
- **B4, tuned elapsed-time reference under leave-one-batch-out** (`b4_elapsed.py`; Table S38).
- **B5, representation-matched sensor comparison** (`b5_representation/`; Table S39): one learner on hand-crafted features for all four
  sensors, and one probe on the frozen round-5 embeddings.
- **B6, thermal deposit facts, ambient-subtracted refit and capture count** (`b6_thermal/`, `b6_captures/`; Table S40).
- **B7, knock-CNN hardware and seeds** (`b7_hardware/`, `knock_seeds/`; Table S41): all-GPU manifest beside the registered mixed
  manifest; seeds 1-4 on the ten partitions (600 fits on the GPU host, shipped; not rerun by `run_all.sh`).
- **Merge note.** B1-B4 and B5-B7 were developed on two branches and merged in 4ccb09f. Their shared helpers were kept apart rather than
  unified: `src/revision1b/common.py` serves B1-B4 and `src/revision1b/common_b57.py` serves B5-B7, so that every shipped table of both
  branches is regenerated by unchanged code. The `REV1B=1` usage comment of `run_all.sh` was moved from the header into the REV1B block, so that lines 1-199 of
  `run_all.sh` are as in v2.4.0: `results/revision1/anchor_window/arm_dependence.csv` cites `run_all.sh:110` (the M0 knock-CNN
  command), and the header lines added in revision 1b had shifted it to line 114 (a first v2.5.0 verification run stopped on this
  text cell; every cited line of `run_all.sh` and `src/` is now as in v2.4.0).
- **Manuscript.** New title: *"A Fruit-Grouped, Confound-Aware Audit of Four-Sensor Durian Ripeness Classification on a Public Dataset"*. Adaptation rounds 2-7 moved from the main text to Supplementary Text E
  (Tables E1-E3, Figure E1). `audit/table_map.csv` follows the revised manuscript: new main Table 7 (B3) and Table 8 (summary of the seven
  rounds); former main Tables 7-8 -> Supplementary Tables E1-E2; rounds 2-7 rows of Table 4 -> Table E3; former Figure 8 -> Figure E1;
  Supplementary Tables S35-S41 added; section references of S30-S34 updated.
- `README.md`, `CITATION.cff`: version 2.5.0, new title, `date-released` 2026-12-01 (provisional, to be confirmed on release).
- `REPRODUCE.md`: optional stage `REV1B=1` and its run time; v2.5.0 verification row (`audit/verification_log_v2.5.0.txt`).

## v2.4.0 — revision 1 for *Digital* (reviewer reanalyses, portability, environment)

Four post hoc analyses requested by the reviewers, specified in `docs/ANALYSIS_PLAN_revision1.md` before any of them was fitted or
scored (commit bac094e, local tag `prereg-revision1`, 30 Nov 2026 07:28 +0700; the tag was not pushed before the analyses were run, so
the plan is time-stamped only by this repository's history). Each writes to `results/revision1/<analysis>/` with RESULTS_SUMMARY.md and
DEVIATIONS.md, and runs as an optional stage of `run_all.sh` (`REVISION1=1`, or `REV1_ANCHOR`, `REV1_ORACLE`, `REV1_LABEL`, `REV1_POWER`).

- **RA1, intake-anchor window** (`src/revision1/anchor_window/`; `DURIAN_ANCHOR_WINDOW=W0|W1`, default W0 = registered): the registered
  code applied only the upper bound of the 0-4-day window; 13 sessions recorded five days before harvest are isolated under W1 (neither
  anchor nor endpoint). Anchors 162 -> 149; endpoint populations and CDR-RO identical; no registered decision changes; PA1, PC1, P1, P2
  move by 1-3.6 pp. Knock-CNN arms refitted on the GPU for both windows (`CNN_DEVICE`, `CNN_SEED` switches; defaults reproduce the shipped fits).
- **RA2, empirical optimal thresholds** (`src/revision1/oracle_thresholds.py`): batchwise and exact joint optima with both constant-class
  boundaries, bootstrap with re-optimization. Replaces the "oracle-threshold bound" wording of v2.3.0; the v2.3.0 tables are kept and reproduced.
- **RA3, label policy** (`src/revision1/label_policy/`): ten partitions x three exclusion sets x four train/score cells, batch-held-out
  arms, 20 matched random-removal draws per set, and (added after the planned results) seed variability of the batch-held-out knock CNN.
- **RA4, planning calculation and portability** (`src/revision1/power_*.py`, `portability_check.py`): planning numbers by variance source
  and decision rule; the three absolute-path reads in `src/protocol/power_analysis.py` removed (outputs unchanged); no machine-specific
  path left in `src/`, `run_all.sh`, `Makefile`.
- **Environment**: `environment.yml` now pins the conda-forge builds with OpenBLAS used for every shipped result; the PyPI wheels of the
  same versions (Apple Accelerate BLAS on macOS) did not reproduce stage 1 (`lobo_table.csv` max |diff| 0.0125). New
  `audit/conda_lock_osx-arm64.txt` (explicit specification of the analysis environment, 329 packages).
- `audit/table_map.csv` follows the revised manuscript (new Table 4, Figures 1 and 7; former Tables 4-7 -> 5-8, Figures 1-6 -> 2-6 and 8;
  Supplementary Figure S7, Tables S30-S34). `posthoc_oracle_headroom.py` docstring no longer calls its result an upper bound;
  `docs/protocol/` carries a note on the revised planning numbers.

## v2.3.2 — verification statements as specified (10 Nov 2026)

Documentation only; code and results are those of v2.3.0.

- `REPRODUCE.md`: the footnote and paragraph under the level table are replaced by the wording of `REPRODUCE_patch_v2.3.1.md` (table of
  what was verified for which version; Levels B and C last run for v1.8.0; per-analysis list). Four factual points differ from the patch
  draft: the label-policy models were re-evaluated from shipped fits (`LABELSENS_REFIT=1` was not set), the stage-4 ablation models were
  refitted, the v1.8.0 refits matched to max |diff| ≤ 3.3e-16 (not 0), and the md5 lists are in `results/round7/DEVIATIONS.md` and
  `docs/round5/emb_md5_list.txt`. This replaces the v2.3.1 wording.
- `audit/verification_log_v2.3.0.txt`: header in the specified form (commit, date, wall time, exit status).

## v2.3.1 — verification record (10 Nov 2026)

Documentation only; code and results are those of v2.3.0.

- `audit/verification_log.txt` renamed `audit/verification_log_v1.8.0.txt` (it records the v1.8.0 run of levels A–C).
- New `audit/verification_log_v2.3.0.txt`: `LABELSENS=1 ANCHOR=1 ./run_all.sh` on a fresh copy of commit b074759, 10 Nov 2026, exit 0;
  the run was interrupted once by a session restart in stage 7 and resumed from `src/audit/search_log.py`, as stated in the log.
- `REPRODUCE.md`: the paragraph under the level table is replaced by a table of which run checked which release and a list of what the
  v2.3.0 run regenerated from cached predictions, re-evaluated from shipped outputs, refitted from features and computed from raw data.

## v2.3.0 — round 7, headroom bound, Figure 1c script, S28–S29 (10 Nov 2026)

- **Round 7 (Rank-then-Anchor).** Plan `docs/ANALYSIS_PLAN_round7.md` and code `src/foundation/round7.py` at `prereg-round7` (35ea496);
  frozen `fit7` predictions and deviation list at `pre-evaluation-round7` (f899f99); both tags were pushed and verified on the remote before
  the next step. `evaluate7` ran once: R7 0.670 vs CDR-RO 0.661, +1.0 pp [−10.7, 11.7], p = 0.865, not beneficial; none of the
  pre-specified wording conditions was met (`results/round7/`). Correction: the results commit message (3e2bc34) and the first version of
  `results/round7/RESULTS_SUMMARY.md` rounded the difference (0.950 pp) to +0.9; it is +1.0 pp.
- **Post hoc oracle-threshold bound** (`src/foundation/posthoc_oracle_headroom.py` -> `results/round7/posthoc_oracle_headroom*.csv`):
  per-batch thresholds chosen on each held-out batch's labels; embedding fusion F3 0.798 (0.717 / 0.780 / 0.847), +13.7 pp [3.2, 24.2] over
  CDR-RO as used and +8.1 pp [−2.7, 19.1] over CDR-RO with its own oracle threshold (thresholds held fixed in the bootstrap; optimistic).
- **Figure 1c script** (`src/audit/fig1c_reference.py` -> `results/fig1c/`): redraws panel c and computes its statistics on the 185-fruit
  log and on the 164 analysis fruits (n, mean, SD, median, Kruskal–Wallis p, Ripe-vs-Overripe AUC with ties counted one half).
- **Supplementary Tables S28** (ranking versus thresholding, compiled from the post hoc parts of S26) **and S29** (round 7 and the oracle
  bound) are built by `src/audit/build_supplementary_tables.py`; S1–S27 are unchanged.
- `run_all.sh`: ANCHOR stage adds round 7, the oracle bound and a rebuild of S24–S29 from the regenerated rounds; stage 6 adds S28–S29 and
  the Figure 1c statistics. `audit/table_map.csv` follows the numbering of the current manuscript (Tables 1–7, Supplementary Tables
  A1–D5 and S1–S29; former Table 7 is now Supplementary Table S28) and gains rows for Table 2, S29, the oracle bound and Figure 1c.

## v2.2.0 — second pre-submission review (5 Nov 2026)

Includes the rounds 4–6 material of v2.0.x (plans `prereg-round4` … `prereg-round6`). v2.1.0 was prepared but never published: its local
commit and the local tag `pre-evaluation-round6` were lost before they were pushed (disclosed in `results/round6/DEVIATIONS.md`, item 7);
the round-6 results were restored from archived copies and are regenerated exactly by `round5.py evaluate6`.

- **One partition manifest for every ten-partition summary.** Partition 0 now uses the CPU knock CNN of the primary partition
  (`intermediate_v14/cnn_cpu_p0`), partitions 1–9 the GPU refits; the GPU refit of partition 0 is a hardware check only (it changed 31 of
  50 summary estimates by up to 2.6 pp macro-F1). `evaluate_v14.py`, `evaluate_v15.py`, `matched_space.py` and `primary_metric.py` are
  updated; S13, S14, S20–S22 and `results/v14`, `v15/fusion_with_ablated_inputs.csv`, `v17`, `v19` are regenerated. Every primary-partition
  value now lies within its ten-partition range (asserted). Sound procedure 0.802 -> 0.803 macro-F1; no conclusion changes.
- **LightGBM comparison models on the reconstructed label.** `src/common_label/lgbm_common_leakage.py` refits the four LightGBM models of
  the single-sensor and leakage tables on the common label (same features, settings and folds; a validation pass reproduces the shipped
  file-label rows and fold statistics exactly) -> `results/common_label/` (`leakage_lgbm_common.csv`, `leakage_table_v22.csv`, refit OOF).
- **Rounds 5–6 in `run_all.sh` (ANCHOR stage)**, with the post hoc diagnostics `posthoc_shift.py`, `posthoc_auc_ci.py` and the new
  `per_batch_ci.py` (per-batch endpoint macro-F1 with fruit-cluster bootstrap CIs; post hoc).
- **Planning files.** `src/protocol/power_analysis.py` (recovered analysis cell; reproduces `docs/protocol/power_analysis.csv` and
  `power_halfwidth_scaling.csv` exactly; figure title now "fruit-level illustration") and `src/protocol/harvest_scenarios.py`
  (`harvest_variance_scenarios.csv`: sessions needed when the true gain varies between harvests). Protocol section 5.5 added.
- **Supplementary Tables S26 (round 5) and S27 (round 6)** in `build_supplementary_tables.py`.
- **Third review.** `src/nested_selection/fold_ranking.py` (`results/v19/single_sensor_fold_ranking*.csv`): the inner selection
- Figures: the manuscript figures are now shipped in `figures/paper/` (Figure1-6, PDF and PNG). The three plots drawn by `src/fusion_figures.py` moved to `figures/diagnostic/` and are labelled as diagnostic (the leakage plot uses the earlier, pre-refit table); the LOBO plot title is now descriptive. `run_all.sh` stage 2 and `make figures` write to `figures/diagnostic/`.
  chose sound in all 50 outer fits, but sound had the highest outer-fold macro-F1 in 34 of 50 folds (selection procedures).
  `primary_metric.py` accepts `DURIAN_P0_PLATFORM=gpu` (GPU refit of partition 0; `results/v19/p0_gpu_check/`, identical to the v2.0
  summaries) and `p0_platform_sensitivity.py` compares the two manifests (means change <= 0.3 pp; 13/13 comparisons unchanged); both run in
  stage 5. `harvest_scenarios.py` now uses the Figure 6 convention (exact z, 104/103 sessions per fruit, nearest session) and defines the
  minimum number of harvests strictly (7 pp: 5 harvests for tau = 5 pp, 17 for tau = 10 pp; previously 4 and 16 at the boundary).
  `audit/table_map.csv` adds the predictions, platform and reproduction level of every item.
- **`check_manuscript_numbers.py`** rewritten for the v2.2 table map (main Tables 3–7, Supplementary A1–D5; 1,320 numbers traced);
  `audit/table_map.csv` renumbered.

## v1.9.1 — comparison roles relabelled (third review round, comment 3)

- H1–H3 are labelled `primary_retrospective` instead of `confirmatory` in `results/v19/comparisons_macro_f1.csv`, Table S22 and
  Table S14: they were designated during revision after the data had been examined, so they are retrospectively designated primary
  comparisons, interpreted as exploratory; Holm's adjustment controls multiplicity within H1–H3 only. Values are unchanged.
- Table S14: the columns `d_acc_pp_primary` / `d_f1_pp_primary` are renamed `..._primary_foldmean` (they are fold-mean differences
  on the primary partition; values unchanged). `results/v14/comparisons_v14.csv` is left as produced by v1.4.
- Comments in `cands.py`, `nsel.py` and `matched_space.py` no longer call the candidate list or the two fixed-configuration fusions
  "pre-specified": the candidates, their preprocessing and the two fusion configurations were developed on this dataset, so the
  nested estimates are conditional on them.

## v1.9.0 — primary metric aligned with the estimates and comparisons (third review round, comment 2)

- **Macro-F1 as the primary metric throughout Tables 3 and 4.** `src/nested_selection/matched_space.py` now also writes the
  session-level outer-fold probabilities of every estimate (`results/v17/matched_space_session_oof.parquet`; its other outputs are
  unchanged). The new stage `src/nested_selection/primary_metric.py` (`results/v19/`) summarizes every development pipeline and
  selection procedure as fold-mean, pooled and across-partition (mean, SD, range) macro-F1 and accuracy with pooled class recall,
  and tests the paired comparisons in macro-F1 and accuracy: pooled primary-partition differences with a fruit-cluster bootstrap
  and a fruit-level permutation test (macro-F1), fruit-clustered McNemar (accuracy), the corrected resampled test over 10 x 5
  folds, partition-level ranges and Holm across H1-H3. The bootstrap and corrected resampled values reproduce
  `results/v14/comparisons_v14.csv`.
- **Supplementary Tables S21 and S22** (`audit/supplementary/`); `audit/table_map.csv` updated.
- **Number check.** `src/audit/check_manuscript_numbers.py` now traces the one- and two-decimal numbers of Tables 3 and 4 as well.
- `CITATION.cff`: the placeholder DOI is removed (the package is cited by its GitHub release).

## v1.8.0 — reproducible audit package (second review round)

Everything the paper depends on is now a versioned file regenerated and checked by `run_all.sh` (see `REPRODUCE.md`, `audit/README.md`).

- **Three verified reproduction levels.** A: tables from cached predictions (`./run_all.sh`); B: predictions from cached features
  (`REFIT=1`); C: features, embeddings and the primary-partition knock CNNs from the raw Zenodo archives (`RAW=1 CNN=1`). Every
  stage regenerates into `results_repro/` or `work/` and is compared with the shipped files (`src/audit/compare_tables.py`,
  `compare_fits.py`).
- **Raw → feature path executed.** `src/audit/verify_raw_features.py` re-runs the per-modality extraction drivers on the archives
  (`audit/raw_verification.csv`). v1.0–v1.7 described these drivers as syntax-checked only.
- **Exclusions with evidence.** `data/raw_file_inventory.csv` (every archive member, size, CRC-32, role; `src/audit/inventory_raw.py`)
  and `audit/exclusion_ledger.csv` (archive members, fruits, sessions and recordings, each with reason and evidence; files named
  TAGAKn are matched to the fruit-log field tags and shown not to change the analysis set).
- **Sessions, labels, partitions.** `audit/sessions.csv`, `audit/fruits.csv`, `audit/fruit_partitions.csv`; Table 1 recomputed
  by `src/audit/table1.py`.
- **Models.** `audit/model_registry.csv` and `audit/configuration_space.csv` generated from the estimator objects;
  `audit/hyperparameter_search_p0.csv` (every grid point of every inner search on p0); fitted models of the four development pipelines
  in `models/primary_p0/` (CNN weights exported through the new optional `CNN_SAVE_WEIGHTS` hook in `cnn_common.py` and
  `cnn_part.py`, which does not touch the random-number stream); `audit/SOFTWARE.md`, `audit/requirements_lock_cpu.txt`.
- **Predictions.** `audit/predictions/` exports every capture- and session-level out-of-fold prediction of every candidate,
  configuration and selection procedure in all partitions, plus every per-fold choice.
- **Tables.** Supplementary Tables S1–S20 as files (`audit/supplementary/`; S1–S5 assembled for the first time);
  `src/sensitivity/sensitivity_tables.py` turns the sound-matching (Table 10, S9) and label-policy (Table 11, S11) analyses and the S6
  summary, previously interactive cells, into a stage; `audit/table_map.csv`; `src/audit/check_manuscript_numbers.py`.
- **Fixes found by the audit.** `run_all.sh` stage 5 compared every file in `results/v15/` including the multispectral ablation that
  it did not produce (passed only because an earlier output was on disk); `environment.yml` described a pip venv although the
  environment is conda-forge; `soundfile` could not find conda's libsndfile when the pipeline was started from `run_all.sh` on macOS
  (System Integrity Protection strips `DYLD_*`), so `src/sound/knock_features.py` now locates it in `$CONDA_PREFIX/lib`; the threaded knock
  extraction could crash intermittently (SIGSEGV) because `libsoxr` (OpenMP) was called from several threads at once, so resampling is
  now serialised with a lock (decoding stays parallel; features unchanged, verified bit for bit); the
  MobileNetV2 embeddings were outside the bundle (now `intermediate_common/rgb/emb_mobilenetv2.npy`); a byte-identical duplicate of the
  EfficientNet-B0 embeddings in `intermediate/rgb/` was removed. Manuscript corrections: 105 (not 104) of the 106 excluded Android
  files are byte-identical to the fruit's other-session file (104 counted duplicate groups); Table 1 thermal quantization now reports
  the exact 1st–99th percentiles of distinct values per frame instead of rounded ranges: Immature 9–33 (5–13 Sep) and 45–124
  (15–17 Sep), Mature 39–168, Overmature 47–239; pooled over all sessions after 13 Sep 40–236 (Section 3.6 text).
- Threads: keep `OMP_NUM_THREADS` >= 4; with one thread three L-BFGS logistic fits drift by up to 0.016 in probability.

## v1.7 — development pipelines versus selection procedures (second review round, comment 1)

- `src/nested_selection/matched_space.py`: on the same 26 candidates as the nested configuration search, the post hoc best
  configuration (sound + RGB mean; 0.908 primary, 0.893 held fixed over ten partitions), the nested configuration choice with fixed
  families (0.897; 0.881) and with selected families (0.897; 0.874); procedure versions of the pre-specified fusions (families selected
  per fold: T+S+R mean 0.888, four-sensor stacking 0.894 over ten partitions) and procedure-level comparisons with sound (fruit-clustered
  McNemar, corrected resampled t). Outputs in `results/v17/`.
- Manuscript: the nested, repeated-partition analysis is now Section 3.2 and Table 3, ahead of the development-pipeline results.

## v1.6 — multispectral band-mapping ablation (response to review, comment 8)

- `src/ablations/ms_wavelength_ablation.py`: the selected multispectral LR refitted without the three wavelength-dependent features,
  with alternative band centres, under 20 random tile orders (all order-dependent features recomputed from stored per-band values;
  published slope/curvature reproduced exactly) and with order-free PLS-DA on raw band means. Primary partition 0.740 (published),
  0.752 without slope/curvature, 0.732–0.762 under random orders; ten partitions 0.750 vs 0.753. Output:
  `results/v15/ms_wavelength_ablation_detail.csv`.

## v1.5 — targeted ablations of acquisition pathways (response to review, comment 6)

- **Thermal quantization** (`src/ablations/thermal_harmonize.py`): every radiometric frame re-quantized to a 0.5 °C grid, features
  recomputed with the original masks (segmentation columns identical); fruit-relative subset of 52 features (15 absolute
  temperature statistics removed). Quantization-only 0.803 → 0.589; thermal 0.840 → 0.818 (SVM) / 0.848 (LightGBM); LOBO still below
  majority on Immature and Overmature.
- **RGB masking** (`src/ablations/rgb_mask_embed.py`): EfficientNet-B0 re-embedding of fruit-mask, stalk-free fruit-body (41-px
  opening) and context-only crops; unmodified crops reproduce the stored embeddings (max diff 6e-7). Probe 0.827 → 0.784 / 0.761;
  context alone 0.736. Fruit-disjoint cross-camera transfer 0.55–0.68 for every variant.
- **Phones** (`src/ablations/cnn_dev.py`, GPU, 150 fits): iPhone-only, Android-only and iPhone-on-dual-session CNNs for ten partitions,
  scored with the dual-phone CNN on the 163 identical dual-phone sessions: dual 0.895, iPhone-only 0.902, Android-only 0.871
  (ten-partition means); iPhone → Android −7.9 pp.
- **Fusion with ablated inputs:** thermal + sound + RGB mean 0.916 / 0.862 (harmonized fruit-relative thermal + stalk-free RGB).
- `src/ablations/evaluate_v15.py` regenerates `results/v15/` from `intermediate_v15/` and the v1.4 intermediates (`run_all.sh` stage 5).

## v1.4 — nested model selection and dependence-aware inference (response to review, comment 4)

- **Nested model-family selection:** 21 candidate families, fixed a priori from the track scripts (`src/nested_selection/cands.py`;
  thermal CNN and RGB fine-tunes excluded), were refitted on every outer fold and every fold pair (`run_fits.py`). For each outer
  fold, each sensor's family and, separately, the best single sensor or mean/product fusion (26 configurations) were chosen from
  inner predictions of the four training folds only (`nsel.py`).
- **Ten fruit partitions:** the primary split plus nine more (same stratification, seeds 1–9; `partitions.csv`). The knock CNN was
  refitted 150 times on a GPU (`cnn_part.py`); on the primary partition GPU and CPU fits agree for 99.3% of sessions.
- **Tests (`stats4.py`):** fruit-clustered McNemar (Durkalski 2003), fruit sign-flip permutation, fruit bootstrap (conditional
  on fitted predictions), and Nadeau–Bengio corrected resampled t over 10 × 5 folds. A confirmatory set (H1–H3) is
  Holm-adjusted; everything else is exploratory.
- **Results** (`results/v14/`):
  - Sound: knock CNN chosen in 5/5 primary folds (0.899) and 36/50 overall; sound is the best single sensor in 50/50 folds.
  - Thermal and RGB: nested selection lowers them by 3.8 and 5.3 pp (post hoc selection optimism).
  - Across partitions: sound 0.885 [0.870–0.899]; T+S+R mean 0.898; 4-sensor stacking 0.900.
  - No confirmatory comparison is significant (Holm p = 1.0).
- **Correction:** the primary split is stratified by maturity × actual endpoint (not × size class, as previously written).
- `run_all.sh` stage 4 reproduces `results/v14/` exactly from `intermediate_v14/`.

## v1.3 — common session label (response to review, comment 3)

- **Found:** the README does not define the Unripe/Ripe/Overripe classes. In the fruit log, 45 of the 49 Ripe sessions
  with a logged ripening day fall exactly on that day (47 within 1 day), and 27 of 49 Overripe sessions fall on the logged
  capsule-splitting day (40 within 1 day). Unripe captures lie 0–4 days after the recorded harvest date (not all on it);
  13 Overmature Unripe sessions are dated 5 days before their recorded harvest date. The file-name ripeness code differs
  between modalities or between the two phones' originals in 12 sessions (9 in the 268-session analysis set).
- **New label policy (model-independent):** (i) unanimous file label kept; (ii) otherwise adjudicated from the fruit log
  with ±1-day tolerance (Overripe if status Overripe and day ≥ splitting − 1; Ripe if status Ripe and day ≥ ripening − 1);
  (iii) otherwise unresolved (none). Labels in `data/session_labels_common.csv` (Table S10). Changes vs v1.2: 2 session
  labels (146 U→O, 37 R→O); 18/1671 thermal, 22/2222 multispectral, 18/1999 RGB captures and 16/432 sound recordings.
- **Retrained on the common label:** the selected model of every modality (thermal SVM-RBF, multispectral LR, RGB probe,
  sound CNN), all nested-stacking refits, random-split arms and LOBO fits (`src/common_label/`). Comparison models
  (LightGBM rows), cross-device and cross-camera experiments keep the v1.2 file-label training and are scored against the
  common label.
- **Sensitivity:** principal comparisons repeated after excluding the 9 disputed sessions, the 7 log-inconsistent sessions
  and the 15 harvest-sign sessions (`results/label_policy_sensitivity.csv`, `results/label_sets.csv`; Table S11).
- **Effect (session accuracy / macro-F1):**
  - Sound: 0.889/0.810 → 0.899/0.828.
  - T+S+R mean rule: 0.899/0.832 → 0.909/0.850.
  - Nested 4-sensor stacking: 0.913/0.854 → 0.909/0.850.
  - Post hoc best: sound + RGB stacking 0.924/0.876.
  - Minimum McNemar p for a fusion gain over sound: 0.19 → 0.12.
  - Thermal (p = 0.005) and RGB (p = 0.008) are now also significantly below sound.
  - Majority rate 0.597 → 0.593.
  - Unchanged: the LOBO collapse and image-sensor leakage.
- The v1.2 tables are kept in `results_v1_2_file_labels/`, and the v1.2 config in `src/fusion_config_v1_2_file_labels.json`.

## v1.2 — sound recording provenance (response to review, comment 2)

- **Found:** the deposited sound metadata lists every iPhone × Android combination of a fruit's original recordings, so
  standardized Android file names were overwritten during release. 106 of the 269 Android recordings in the analysis set
  contain the fruit's OTHER session (opposite label); 104 of them are byte-identical (MD5) to that session's file.
  iPhone recordings are unaffected.
- **Verification:** each shipped file was matched to its original by byte size, recovering the original name and timestamp
  (iPhone timestamps +8 h). The recovered dates were compared with the fruit's thermal/multispectral/RGB capture dates: all 538
  fall exactly on an image capture date. See `data/sound_recording_manifest.csv` (Table S7, 562 files) and
  `data/sound_session_evidence.csv` (Table S8).
- **Fix:** the 106 recordings in `data/sound_exclude_wrong_session.txt` are excluded via `DURIAN_SOUND_EXCLUDE`, leaving 432.
  Retrained: the sound CNN (5 folds, 10 nested fold pairs, random split, cross-device, LOBO) and the classical sound models.
  The fusion tables were regenerated. A refit without the exclusion reproduces the earlier knock-level predictions exactly
  (`src/nested/cnn_clean.py`).
- **Effect:**
  - Sound: 0.876/0.803 → 0.889/0.810.
  - Nested 4-sensor stacking: 0.899/0.839 → 0.913/0.854.
  - T+S+R mean rule: 0.907/0.848 → 0.899/0.832.
  - No fusion gain over sound is significant (McNemar p ≥ 0.19).
  - The random-split sound "deflation" (up to −26 pp) disappears (±1.4 pp).
  - The iPhone–Android gap disappears: recording accuracy 0.88 vs 0.90; cross-device transfer 0.81–0.86.
  - Unchanged: LOBO collapse and image-sensor leakage.
- `results/sound_matching_sensitivity.csv` gives metrics by sound-evidence stratum and for the iPhone-only variant.
- The v1.1 tables are kept in `results_v1_1_pre_sound_audit/`.

## v1.1 — nested stacking (response to review)

- **Fixed:** the stacked logistic-regression meta-learner was trained on global out-of-fold base-model
  probabilities. Each OOF prediction for a training session came from a base model whose training set
  contained the outer test fold, so test labels influenced the stacker indirectly.
- **Now:** fully nested stacking (`src/nested/`). For each outer test fold k and each other fold j, base
  models are refit on the three remaining folds with their own inner GroupKFold grid search. This yields 10 fold-pair
  refits per sensor. The stacker for fold k sees only inner-OOF predictions and is tuned by GroupKFold(3).
  - sklearn refits reproduce the stored global OOF exactly (max diff 0.0).
  - CNN refits use the same architecture, epochs, and seed.
- **Effect:** four-modality stacking went from 0.913/0.857 to 0.899/0.839 (acc/macro-F1). The two-class
  four-modality stacking went from 0.989 to 0.978. Other stacking subsets moved by −4.4 to +3.0 pp
  (`results/nested_vs_global_stacking.csv`). The mean/product rules, early fusion, single sensors,
  leakage and LOBO tables are unchanged.
- The old tables are kept in `results_v1_global_stacking/` for audit.
- `intermediate/nested/` holds the fold-pair base-model probabilities, so `run_all.sh` needs no retraining.
  Regenerating them requires the raw archives and `python src/nested/base_models.py` and `python src/nested/cnn_pairs.py`
  (about 10 min per CNN fit on CPU), followed by `python src/nested/nested_stacking.py`.

## 1.0.0 - 2026-10-28  (bundle prepared for GitHub / Zenodo)
- First public bundle: frozen splits, cleaned analysis scripts, intermediate out-of-fold predictions, final
  result tables.  The fusion stage (`src/fusion_pipeline.py`) was re-run from this bundle and reproduces
  `results/fusion_results.csv` and all derived tables exactly (max |diff| = 0 on every numeric column).

### Fold table v2 (`data/durian_mm_capture_folds.csv`) - sound rows de-duplicated
- v1 of the frozen capture table listed each sound recording once per *thermal session* of the same fruit,
  giving 1002 sound rows for 538 physical recordings (the knock files carry no capture date, so a recording
  could not be assigned to one of the fruit's two sessions from its name).  v2 keeps one row per recording
  (538 rows).  Fold assignments (`fold_fruit`, `fold_random`), labels, fruit ids and all rows of the three
  image modalities are identical between v1 and v2 (verified cell by cell).
- The thermal and multispectral out-of-fold files in `intermediate/oof/` were produced with v1 and the RGB
  files with v2; because the non-sound rows are identical this has no effect on any result.
- Sound results were computed on `data/durian_mm_sound_recordings.csv` (538 rows): the de-duplicated table
  whose `date_captured` was assigned by matching each recording's label to the date on which the image
  modalities recorded that fruit with the same label (`date_src = matched_label`, 524 rows) or, for 14
  recordings whose label does not occur in the image modalities, the fruit's endpoint date
  (`date_src = endpoint_fallback`).  Column `date_captured_frozen` keeps the v1/v2 date for traceability.
- KNOWN DISCREPANCY (not corrected here, to keep the published table byte-identical to what the paper's
  per-modality runs used): the 538 sound rows of v2 carry `date_captured` values that match the image
  modalities' session dates for only 146 of 269 sound sessions; the recordings table above aligns all 269.
  Anyone re-running the sound track must use `durian_mm_sound_recordings.csv` (the scripts do), not the
  sound rows of the capture table.  A v3 that merges the matched dates into the capture table is planned.

### Known limitations of the analysis code
- The per-modality tracks were developed interactively; `src/session_traces/*.py` are the literal executed
  cells, and `src/<modality>/*_models.py` / `*_pipeline.py` are consolidated final-state drivers that were
  syntax-checked but not re-executed end-to-end for this bundle (they require the raw Zenodo archives and
  several hours of CPU time).  Their expected outputs are shipped in `intermediate/`.
- Scikit-learn/LightGBM/PyTorch results on CPU are deterministic for the seeds used (42; 42+k per CNN fold)
  on the machine where they were produced; bit-identical reproduction across BLAS builds is not guaranteed
  for the trained models, whereas the fusion stage is exactly reproducible from the shipped OOF files.
