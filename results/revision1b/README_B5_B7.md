# Revision 1b, B5-B7: files and how they were made

Plan: `docs/ANALYSIS_PLAN_revision1b.md`. Results: `SUMMARY_pipeline.md` (generated from the tables below). Departures: `DEVIATIONS.md`.
Reproduction: `REV1B=1 bash run_all.sh` (or `bash src/revision1b/run_b5_b7.sh`) regenerates every table from the shipped fits and compares
it with the shipped copy (`verification_b5_b7_default.txt`); with `REV1B_REFIT=1`, `R5_EMB=<round-5 embeddings>` and
`DURIAN_DATA_ROOT=<Zenodo zips>` it also refits B5(a), the B5(b) round-5 probes and the B6(a) thermal candidates and re-reads the thermal
archive (`verification_b5_b7_full_refit.txt`: all tables identical; refitted thermal arrays within 3.3e-16 of the shipped ones). Local environment: conda env
`durian-v240` (conda-forge OpenBLAS), macOS, `OMP_NUM_THREADS=4`.

| folder | analysis | code (`src/revision1b/`) | main tables |
|---|---|---|---|
| `b5_representation/` | B5(a) same learner on hand-crafted features; B5(b) frozen embeddings + one linear probe | `b5_representation/fit_matched.py`, `fit_probes.py`, `summarize_b5.py` | `b5_summary.csv`, `b5_ranking.csv`, `b5_contrasts.csv` |
| `b6_thermal/` | B6(a) thermal deposit facts; ambient-subtracted refit | `b6_thermal/thermal_facts.py`, `ambient_refit.py`, `summarize_b6a.py` | `thermal_facts.csv`, `thermal_files.csv`, `thermal_ambient_summary.csv`, `thermal_ambient_contrasts.csv`, `ambient_proxy_by_label.csv` |
| `b6_captures/` | B6(b) k = 1, 2 captures per session (registered manifest) | `b6_captures/capture_count.py`, `summarize_b6b.py` | `capture_count_summary.csv`, `capture_count_contrasts.csv`, `captures_per_session.csv` |
| `b7_hardware/` | B7(a) all-GPU manifest beside the registered one | `b7_hardware/all_gpu_manifest.py` (+ capture count with `DURIAN_P0_PLATFORM=gpu`) | `all_gpu_values.csv`, `all_gpu_intervals.csv` |
| `b7_knock_seeds/` | B7(b) knock-CNN seeds 1-4 (+ shipped 42), ten partitions, GPU host | `knock_seeds/cnn_part_seed.py`, `host_seeds.sh`, `jobs.txt`; `b7_hardware/seed_eval.py` | `seed_variability.csv`, `seed_estimates.csv`, `seed_contrasts.csv`, `seed42_check.csv` |

GPU host run (B7b): `host_seeds.sh` on the RTX 3090 Ti host, env `flyvis-cuda` (torch 2.14.1+cu130, cuDNN 9.24, deterministic cuDNN; the
environment of `intermediate_v14/cnn`), inputs = the input files of the shipped ten-partition GPU job; `env.txt`, `host_logs/`. The 600 fits
took about 53 minutes in four concurrent processes (one per seed); six seed-42 refits were byte-identical to the shipped fits.
