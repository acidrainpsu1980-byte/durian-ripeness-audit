# Revision 1, RA4 — deviations from `docs/ANALYSIS_PLAN_revision1.md` and choices the plan left open

1. **Guard instead of a machine without the paths.** The three absolute paths removed from `src/protocol/power_analysis.py` exist on the
   machine on which this track was run, and the process could not be denied access to them at the operating-system level. The run "from a
   place where the paths do not exist" is therefore a guarded run: `pandas.read_csv` and `pandas.read_parquet` refuse every path outside the
   repository and log every path read (`src/revision1/portability_check.py guard`). The v2.3.2 script fails under this guard at line 217; the
   fixed script completes. A run on a second machine is part of the clean-environment record of the release, which is not in this track.
2. **Paths that are listed and not edited.** The plan asks for a search of `src/` for machine-specific paths. Absolute paths occurred only in
   `power_analysis.py` (three lines, removed). Two other kinds of location assumption were found and kept: the home-relative default work
   directory of the GPU extraction script (`src/foundation/extract_r5.py`; not edited because its md5 is the provenance record of the frozen
   embeddings in `docs/round5/emb_md5_list.txt`), and five scripts that expect the repository as a directory named `durian_ripeness_repo`
   (not called by `run_all.sh`). They are in `path_scan.csv` with their status.
3. **Rule (i) is one-sided.** "The 95% interval excludes zero" is implemented as "the lower bound is above zero", as in the shipped formula and
   in the registered code (`ci_f1_lo_pp > 0`). Intervals lying entirely below zero are counted separately (`n_upper_bound_below0`).
4. **Complete criterion in the normal model.** The plan does not say how the permutation test enters an analytic calculation. Here its
   critical gain is estimated on the same fruit resamples as the half-width and scaled as c_perm/√fruits; success is d̂ > max(3 pp, c/√n,
   c_perm/√n). The simulation applies the registered computation itself and is reported next to the model.
5. **Simulation settings.** 1,000 simulated harvests per cell and sizes up to 12 times the present one (shipped: 200 and 8 times); 2,000
   bootstrap resamples and 20,000 permutations per harvest, as registered (the shipped simulation used 1,000 resamples and no permutation).
   The bootstrap weights are drawn as multinomial counts and the permutation signs as bits; both have the registered distribution but not the
   registered random stream, which is specific to the 103 fruits. Gains are imposed by flipping predictions, as shipped, so the imposed
   gains are 5.01–5.10, 6.93–7.02 and 9.80–9.91 pp rather than exactly 5, 7 and 10 (`simulation_candidates.csv`).
6. **Additions that the plan does not list.** A resampling interval for each scaling constant and for the ratio between sources; the rule of
   the shipped simulation (interval and 3 pp minimum) and the Holm variant for two primary contrasts as additional rows; the power of the
   sizes tabulated so far; a requirement estimated from the simulation. The Holm variant differs from the shipped `*_holm2` columns, which
   apply α = 0.025 to the interval; here it applies to the permutation p, as registered.
7. **`run_all.sh`.** The RA4 stage is added behind `REVISION1=1` or `REV1_POWER=1`; without them the script is unchanged. Only this stage was
   executed for the rerun from an empty directory; the seven default stages and the other optional levels were not rerun in this track.
8. **Not changed.** `docs/protocol/` (protocol text, methods note, tables, shipped figure) and the docstring of `power_analysis.py`, which
   still describes the simulation as "power of the decision rule".
