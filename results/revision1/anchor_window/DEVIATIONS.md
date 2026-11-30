# RA1 (anchor window) — deviations from and additions to `docs/ANALYSIS_PLAN_revision1.md`

Written 30 November / 1 December 2026 with the results. Nothing planned was dropped: every arm of rounds 1–7 that reads the anchor
set was rerun under W0 and W1 with the same code on the same platform in the same run; arms that do not read it are listed with the
code evidence (`arm_dependence.csv`).

## Departures and choices the plan left open

1. **Platform of the knock CNNs.** The Mac holds no raw audio, so the retrained knock CNNs (round-1 M1, LOBO and primary partition;
   round-4 K1–K6) were fitted on the GPU host (RTX 3090 Ti, torch 2.8.0+cu128, `CNN_DEVICE=cuda`, deterministic cuDNN, TF32 off) under
   both windows. The registered fits are Mac CPU fits (torch 2.14.1). As the plan foresees, W0 therefore differs from the registered
   values of PA1, PA2, P1 and P2 by a refit; the W0 − registered difference is reported next to W1 − W0 (section 5 of the summary).
2. **Round 4 does read the anchor set.** The plan expected only a check that no pair changes. No pair, training knock or test knock
   changes, but `paired_cnn.py` normalizes its input over the endpoint *and intake* knocks of the training fruits, and the K6 donor
   assignment is drawn over the fruits with a baseline; all 48 round-4 networks per window were therefore refitted.
3. **Arms not refitted.** A1ft (BEATs fine-tuning, round 5): its training and test knock index sets are identical under W0 and W1
   for all 8 jobs (`host_fits/W*/round5/a1ft_index_sets.json`), so the shipped fit is used under both windows. M0, M2 and the round-2
   networks read no anchor statistic and were not refitted.
4. **All-session scopes under W1.** Score rows over all 268 sessions (`all_model_scored`, `all_capture_day_anchors`, round-2 `all_268`)
   are computed under W1 over the 255 sessions with a known status (the 13 uncertain sessions are in neither set). Endpoint scores and
   every primary contrast are unaffected by this choice (the endpoint populations are identical).
5. **M2 and M6** standardize on all verified captures/knocks of a batch, which include the uncertain-date captures. These are not
   anchor statistics and were left as registered.
6. **Exploratory addition (not in the plan): seed replicates.** M1, K1 and K4 (LOBO) refitted with seeds 43–46 under both windows
   (72 extra GPU fits, `seed_fits/`, `seed_control*.csv`), added after the W0/W1 tables had been seen. Point estimates only; the wording
   rule is applied to the planned seed-42 comparison.
7. **Addition: endpoint prediction changes** (`endpoint_prediction_changes.csv`, `src/revision1/anchor_window/endpoint_prediction_changes.py`):
   per arm and batch, the endpoint sessions whose prediction differs between W1 and W0.
8. **Location of this file.** The plan names `results/revision1/DEVIATIONS.md`; as for the other revision-1 analyses, the deviations of
   RA1 are kept in this directory.

## Provenance after a platform restart (replacement agent)

9. The agent that made the host fits stopped responding after a platform restart. Its Mac-side output directory (tables, `controls/`,
   RESULTS_SUMMARY.md) was lost; the host fits (`host_fits/W0`, `W1`, pulled from the host as used for the tables), the host confirmation
   rerun, the kit the host ran and the seed fits (`seed_fits/`, pulled from `~/durian_rev1/anchor/out_seeds`) were not. No fit was
   repeated. Every table, the seed control and RESULTS_SUMMARY.md were regenerated from these fits with `run_anchor_window.sh`.
10. **Controls recreated rather than copied** (the host-side JSON files were lost; the underlying host outputs were not):
    - `controls/clean_rerun_host_compare.csv`: recomputed on the Mac by comparing the first host run with the confirmation rerun file by
      file (211 files: 196 byte-identical, 15 logs differing only in run times / source hashes). Between the two runs
      `src/anchor_physics/evaluate.py`, `round2.py` (imported by `round5.py`) and the Mac-side summary scripts changed
      (`controls/src_md5_host_first_W*.txt` vs `src_md5_host_confirm_W*.txt`); the confirmation rerun used the final code, which is the code
      in this repository, and reproduced every fit output byte for byte.
    - `controls/default_path_cpu_check.json` and `controls/gpu_determinism_check.json`: recomputed from the host outputs
      `~/durian_rev1/anchor/test_cpu` (original v2.3.2 vs patched `cnn_common.py` / `paired_cnn.py`, host CPU, default settings: bit-identical)
      and `test_det` (same GPU fit twice: bit-identical). These test fits were made by the earlier agent during development (30 Nov,
      07:50 and 17:37 host time); which exact revision of the patch they used is not recorded beyond the file dates.
    - `controls/verify_sound_inputs.json` and `controls/round4_norm_constants.json`: the host files, copied unchanged.
    - `controls/W0_shipped_inputs_compare.log` and `controls/clean_rerun_mac_compare.log`: written by `run_anchor_window.sh` on the Mac.
11. **Shipped ANCHOR block with the patched scripts.** To show that the default behaviour is unchanged, the `ANCHOR=1` block of `run_all.sh`
    was run on its own (extracted verbatim, with the header lines that set the environment) rather than the whole `run_all.sh`: v21 and
    round2–round7 (59 tables) and the protocol tables (3) identical. Its supplementary step needs the outputs of stages 1–4 in
    `results_repro/`; these were copied from `results/` (not regenerated), after which S24–S29 (6 tables) are identical
    (`controls/run_all_ANCHOR_stage_tail.log`, which also records the two failed attempts before the copy).
12. **Branch base.** The branch `rev1-anchor` is based on the integrated repository commit a00a082 (v2.3.2 + plan + the RA2, RA3, RA4
    branches + environment.yml), not on bac094e as in the original task, as instructed by the lead. `src/protocol/power_analysis.py`
    of the kit (the bac094e version) was not brought in; the integrated version (RA4) is kept.
