"""Revision 1, RA4: writes results/revision1/power/RESULTS_SUMMARY.md and Figure6_caption.md from the tables of power_sensitivity.py and
portability_check.py, so that every number in the summary is read from a result file.  usage (repo root): python src/revision1/power_summary.py
"""
import os, json
import numpy as np, pandas as pd

OUT = os.environ.get("REV1_POWER_OUT", "results/revision1/power")
rd = lambda f: pd.read_csv(f"{OUT}/{f}")
CHK, K, PL, SIM, CA, TS, SV, G, PS = (rd(f) for f in ["contrast_check.csv", "scaling_constants.csv", "planning_numbers.csv", "power_simulation.csv",
                                                      "simulation_candidates.csv", "power_at_tabulated_sizes.csv", "shipped_vs_new_simulation.csv",
                                                      "guard_runs.csv", "path_scan_summary.csv"])
SCAN = rd("path_scan.csv"); INFO = json.load(open(f"{OUT}/run_info.json"))
SRC = ["F1 - CDR-RO", "R6 - CDR-RO", "F3 - CDR-RO"]; DELTAS = [5, 7, 10]
LAB = {"ci_excl0": "(i) interval excludes zero", "ci_excl0_gain3": "(i) + gain ≥ 3 pp", "complete": "(ii) complete criterion",
       "complete_holm2": "(ii) with Holm over two contrasts"}


def md(df):
    h = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return h + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.values) + "\n"


def pl(s, rule, d): return PL[(PL.variance_source == s) & (PL.rule == rule) & (PL.delta_pp == d)].iloc[0]
def ts(n, s, d): return TS[(TS.n_sessions == n) & (TS.variance_source == s) & (TS.delta_pp == d)].iloc[0]
kk = K.set_index("variance_source"); ck = CHK.set_index("variance_source")
f0 = lambda x: f"{x:.0f}"; f1 = lambda x: f"{x:.1f}"; f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"

# ---- tables
t_src = pd.DataFrame([{
    "variance source": s, "macro-F1 (candidate / CDR-RO)": f"{ck.loc[s].macro_f1_candidate:.3f} / {ck.loc[s].macro_f1_CDR_RO:.3f}",
    "Δ, pp [95% CI]": f"{ck.loc[s].d_f1_pp:+.1f} [{ck.loc[s].ci_lo_pp:.1f}, {ck.loc[s].ci_hi_pp:.1f}]", "permutation p": f3(ck.loc[s].p_perm),
    "sessions changed": int(ck.loc[s].sessions_changed), "half-width at 104 sessions, pp": f2(ck.loc[s].halfwidth_pp),
    "constant c (half-width = c/√fruits) [95% resampling interval]": f"{kk.loc[s].c_halfwidth:.1f} [{kk.loc[s].c_lo:.1f}, {kk.loc[s].c_hi:.1f}]",
    "free exponent": f3(kk.loc[s].free_exponent), "c relative to F1 [95% interval]": f"{kk.loc[s].c_ratio_to_F1:.3f} [{kk.loc[s].c_ratio_to_F1_lo:.3f}, {kk.loc[s].c_ratio_to_F1_hi:.3f}]",
    "fruits needed relative to F1 (c²)": f3(kk.loc[s].n_ratio_to_F1), "permutation critical gain / half-width (p<0.05; p<0.025)": f"{kk.loc[s].perm05_over_halfwidth:.3f}; {kk.loc[s].perm025_over_halfwidth:.3f}"}
    for s in SRC])
rows = []
for d in DELTAS:
    for s in SRC:
        for rule in ["ci_excl0", "ci_excl0_gain3", "complete", "complete_holm2"]:
            r = pl(s, rule, d)
            rows.append({"true gain": f"+{d} pp", "variance source": s, "rule": LAB[rule], "fruits": f0(r.fruits_80pct), "endpoint sessions": f0(r.sessions_80pct),
                         "sessions, interval from the variability": f"{r.sessions_80pct_c_lo:.0f}–{r.sessions_80pct_c_hi:.0f}",
                         "ratio to the number tabulated so far": f2(r.ratio_to_shipped_F1_rule_i), "binding condition": r.binding_condition_at_n80,
                         "simulation: sessions [95% Monte Carlo interval]": f"{r.sim_sessions_80pct:.0f} [{r.sim_sessions_80pct_lo:.0f}, {r.sim_sessions_80pct_hi:.0f}]",
                         "enrolment at 10% attrition": int(r.enrolment_10pct_attrition)})
t_plan = pd.DataFrame(rows)
t_short = pd.DataFrame([{"true gain": f"+{d} pp", **{f"{s.split(' ')[0]}, {lab}": f0(pl(s, rule, d).sessions_80pct) for s in SRC for rule, lab in [("ci_excl0", "(i)"), ("complete", "(ii)")]}}
                        for d in DELTAS])
t_ts = pd.DataFrame([{"endpoint sessions": n, "true gain": f"+{d} pp", **{f"{s.split(' ')[0]} (i)": f3(ts(n, s, d).power_ci_excl0) for s in SRC},
                      **{f"{s.split(' ')[0]} (ii)": f3(ts(n, s, d).power_complete) for s in SRC}} for n in [104, 197, 401, 786] for d in DELTAS])
S = SIM.copy(); S["gap_i"] = S.power_sim_ci_excl0 - S.power_model_ci_excl0; S["gap_ii"] = S.power_sim_complete - S.power_model_complete
S["sd_ratio"] = S.sd_d_pp / S.model_sigma_pp; S["hw_ratio"] = S.mean_halfwidth_pp / S.model_halfwidth_pp
t_sim7 = pd.DataFrame([{"fruits": int(g.n_fruits.iloc[0]), "endpoint sessions": f0(g.n_sessions.iloc[0]),
                        **{f"{s.split(' ')[0]} (ii) simulated [95% CI] / model": (lambda r: f"{r.power_sim_complete:.3f} [{r.power_sim_complete_lo:.3f}, {r.power_sim_complete_hi:.3f}] / {r.power_model_complete:.3f}")(g[g.variance_source == s].iloc[0]) for s in SRC}}
                       for _, g in S[S.delta_target_pp == 7].groupby("n_fruits")])
t_cand = CA.assign(**{c: CA[c].map(f2) for c in ["observed_gain_pp", "delta_imposed_mean_pp", "delta_imposed_min_pp", "delta_imposed_max_pp"]})
t_cand.columns = ["variance source", "observed gain, pp", "target, pp", "imposed gain: mean", "min", "max", "predictions flipped: min", "max ", "direction"]
t_sv = SV[SV.n_sessions.isin([104, 208, 416, 832])].copy()
t_sv = pd.DataFrame([{"endpoint sessions": int(r.n_sessions), "true gain": f"+{int(r.delta_pp)} pp", "shipped simulation (200 replicates)": f3(r.shipped_power_sim_200rep),
                      "shipped formula": f3(r.shipped_power_analytic), "new simulation, shipped rule [95% CI]": f"{r.new_power_sim_ci_excl0_gain3:.3f} [{r.new_lo:.3f}, {r.new_hi:.3f}]",
                      "new simulation, rule (ii)": f3(r.new_power_sim_complete)} for r in t_sv.itertuples()])
t_scan = PS.copy(); t_scan.columns = ["version", "class", "lines", "files", "files scanned"]
t_guard = pd.DataFrame([{"version of power_analysis.py": r.version, "completed": r.completed, "error": (f"{r.error} (line {int(r.error_line)})" if isinstance(r.error, str) and r.error else "none"),
                         "reads inside the repository": int(r.reads_inside_repo), "reads outside (refused)": int(r.reads_outside_repo_refused),
                         "two CSV files identical to docs/protocol": r.csv_identical_to_shipped, "figure written": r.figure_png_and_pdf_written,
                         "max pixel difference to the shipped PNG": r.figure_max_abs_pixel_diff_vs_shipped_png if pd.notna(r.figure_max_abs_pixel_diff_vs_shipped_png) else "not written"} for r in G.itertuples()])
kept = SCAN[(SCAN.version == "worktree")][["file", "line", "pattern_class", "text"]].copy(); kept["text"] = kept.text.str.slice(0, 90).str.replace("|", "/")
kept.columns = ["file", "line", "class", "text"]

# ---- headline quantities
r6, f1_ = "R6 - CDR-RO", "F1 - CDR-RO"
p_i, p_ii = pl(f1_, "ci_excl0", 7), pl(r6, "complete", 7); p_r6i = pl(r6, "ci_excl0", 7); p_f1ii = pl(f1_, "complete", 7)
t401_f1, t401_r6 = ts(401, f1_, 7), ts(401, r6, 7)
rule_eff = PL.pivot_table(index=["delta_pp", "variance_source"], columns="rule", values="sessions_80pct")
re_min, re_max = (rule_eff.complete / rule_eff.ci_excl0).min(), (rule_eff.complete / rule_eff.ci_excl0).max()
h2_min, h2_max = (rule_eff.complete_holm2 / rule_eff.ci_excl0).min(), (rule_eff.complete_holm2 / rule_eff.ci_excl0).max()
g3_same = bool(np.allclose(rule_eff.ci_excl0_gain3, rule_eff.ci_excl0))
n_rep = int(SIM.replicates.sum()); n_up = int(SIM.n_upper_bound_below0.sum())
n_g3 = int((SIM.hits_ci_excl0 - SIM.hits_ci_excl0_gain3).sum()); n_perm = int((SIM.hits_ci_excl0_gain3 - SIM.hits_complete).sum())
sim_in = bool(PL.sim_within_simulated_range.all()); simrat = PL.sim_sessions_80pct / PL.sessions_80pct
rerun = open(f"{OUT}/rerun_compare.txt").read().strip() if os.path.exists(f"{OUT}/rerun_compare.txt") else "(not recorded)"
A_before = int(PS[(PS.version != "worktree") & (PS.pattern_class == "A_absolute")].lines.sum()); A_after = int(PS[(PS.version == "worktree") & (PS.pattern_class == "A_absolute")].lines.sum())
nfiles = int(PS[PS.version == "worktree"].files_scanned.iloc[0])

caption = f"""**Figure 6 (replacement). Fruit-level planning illustration: sensitivity to the source of paired variability and to the decision rule.**
(a) Power to declare a true gain of +7 pp in macro-F1 over the protocol-gated classifier (CDR-RO) as a function of the number of endpoint
sessions in a new harvest. Colours give the contrast from which the paired per-fruit variability is taken, each measured on the same
{INFO['population_sessions']} leave-one-batch-out endpoint sessions ({INFO['fruits']} fruits): anchored fusion (R6, the contrast proposed for confirmation; half-width of the 95%
interval {kk.loc[r6].c_halfwidth:.1f}/√fruits pp), concatenation fusion (F3; {kk.loc['F3 - CDR-RO'].c_halfwidth:.1f}/√fruits) and probability-mean fusion (F1, the source used so far; {kk.loc[f1_].c_halfwidth:.1f}/√fruits).
Solid lines: normal model under the complete superiority criterion of Section 3.4 (gain ≥ 3 pp, bootstrap 95% interval excluding zero, permutation
p < 0.05, one primary contrast); dashed lines: the interval criterion alone. Points: simulation that applies the registered computation
(2,000 fruit-cluster bootstrap resamples, 20,000 fruit-level permutations) to {INFO['replicates_per_cell']:,} simulated harvests per point; bars are Wilson 95% intervals.
(b) Endpoint sessions needed for 80% power for true gains of +5, +7 and +10 pp. Filled markers: complete criterion, with the 95% resampling
interval of the variability estimate (1,000 batch-stratified fruit resamples); open markers: interval criterion alone; dotted lines and grey
numbers: the requirements tabulated so far (F1 variability, interval criterion). With the variability of the anchored contrast and the complete
criterion, +7 pp needs {p_ii.sessions_80pct:.0f} sessions ({p_ii.sessions_80pct_c_lo:.0f}–{p_ii.sessions_80pct_c_hi:.0f}) instead of {p_i.sessions_80pct:.0f}. Fruits are resampled within the three existing batches; variation between
harvests is not modelled, so all numbers are lower bounds for a confirmatory study (Table D5).
"""
open(f"{OUT}/Figure6_caption.md", "w").write(caption)

txt = f"""# Revision 1, RA4 — planning calculation: variance source, decision rule, portability

Post hoc sensitivity analysis under `docs/ANALYSIS_PLAN_revision1.md` (tag `prereg-revision1`, section RA4), requested by Reviewer 2
(comment 11) and Reviewer 4 (comment 7 and the portability comment on `src/protocol/power_analysis.py`). Nothing in `docs/protocol/` is replaced; the registered analyses of rounds 1–7 are unchanged.
Code: `src/revision1/power_sensitivity.py`, `power_figure.py`, `portability_check.py`, `power_summary.py` (this file is generated by the last one
from the result tables). Population: the {INFO['population_sessions']} gated leave-one-batch-out endpoint sessions of {INFO['fruits']} fruits used in rounds 5 and 6 (Ripe 56, Overripe 48).

## 1. What the shipped script implements (read from `src/protocol/power_analysis.py`)

- **Predictions that supply the variance.** The per-fruit paired counts of **F1** (equal-weight mean of the Ripe/Overripe probabilities of the
  BEATs probe A1 and the three DINOv2 probes, `results/round5/probe_sessions.parquet`, split `lobo`) against **CDR-RO** (variant M0 of
  `results/v21/lobo_cnn_sessions.parquet`, argmax over Ripe/Overripe). This is the round-5 primary contrast Q2
  ({ck.loc[f1_].d_f1_pp:+.1f} pp [{ck.loc[f1_].ci_lo_pp:.1f}, {ck.loc[f1_].ci_hi_pp:.1f}]), not the contrast proposed for confirmation (R6, anchored fusion, against CDR-RO).
  Only the *spread* of the paired difference is taken from these predictions (the half-width of the fruit-cluster bootstrap interval as a
  function of the number of fruits); the true gain is an input (+5, +7, +10 pp).
- **Relevance of that source to the proposed comparison.** F1 − CDR-RO and R6 − CDR-RO share the reference arm, the {INFO['population_sessions']} sessions, the metric
  and the resampling unit (fruit); they differ in the candidate arm. The spread of a paired difference is driven mainly by the number of fruits on which
  the two arms disagree: F1 changes {int(ck.loc[f1_].sessions_changed)} of the 104 CDR-RO predictions, R6 changes {int(ck.loc[r6].sessions_changed)}. F1 − CDR-RO is therefore a proxy, and on these data
  it gives a smaller spread than the contrast it stands for (Section 2).
- **Decision rule of the tabulated requirements and of the curves.** `power_analytic` is Φ(δ/σ − 1.96) with σ = c/(1.96 √fruits): the probability
  that the lower bound of the 95% interval is above zero. The requirements 786 / 401 / 197 endpoint sessions come from this formula. It contains
  neither the 3 pp minimum gain nor the permutation test: it is rule (i), not the complete criterion of Section 3.4.
- **Decision rule of the simulation (points of the figure, columns `power_*_sim`).** `hits += (lo > 0) and (d_point >= 0.03)`: lower bound above
  zero and a gain of at least 3 pp; no permutation test.
- **Holm columns.** The `*_holm2` columns apply z = 2.2414 (α = 0.025) to the interval; in the registered rule the Holm adjustment applies to the
  permutation p, and the interval stays at 95%.

## 2. The three variance sources

{md(t_src)}
The three contrasts are recomputed with the registered code (`evaluate.paired`) and equal the shipped values (largest difference
{CHK.max_abs_diff_vs_shipped_contrast.max():.1g}). The half-width scaling uses the shipped procedure and seeds; the F1 rows equal
`docs/protocol/power_halfwidth_scaling.csv` (largest difference {INFO['F1_scaling_rows_max_abs_diff_vs_shipped']:.1g}), and the same resampled fruits are used for the three sources.
The spread of the anchored contrast is the largest: c = {kk.loc[r6].c_halfwidth:.1f} against {kk.loc[f1_].c_halfwidth:.1f} for F1, a ratio of {kk.loc[r6].c_ratio_to_F1:.3f}
(95% resampling interval {kk.loc[r6].c_ratio_to_F1_lo:.3f}–{kk.loc[r6].c_ratio_to_F1_hi:.3f}; larger in {100 * kk.loc[r6].share_of_resamples_c_above_F1:.1f}% of 1,000 fruit resamples), so the number of fruits scales by {kk.loc[r6].n_ratio_to_F1:.3f}.
{'The interval of the ratio includes 1: with 103 fruits the difference between the sources is itself not resolved' if kk.loc[r6].c_ratio_to_F1_lo <= 1 <= kk.loc[r6].c_ratio_to_F1_hi else 'The interval of the ratio excludes 1'}, and each constant is known
only to about ±{100 * (kk.loc[f1_].c_hi - kk.loc[f1_].c_lo) / 2 / kk.loc[f1_].c_halfwidth:.0f}% (F1) and ±{100 * (kk.loc[r6].c_hi - kk.loc[r6].c_lo) / 2 / kk.loc[r6].c_halfwidth:.0f}% (R6).
The permutation test needs a slightly larger gain than the interval: its critical gain is {kk.perm05_over_halfwidth.min():.3f}–{kk.perm05_over_halfwidth.max():.3f} half-widths at p < 0.05
and {kk.perm025_over_halfwidth.min():.3f}–{kk.perm025_over_halfwidth.max():.3f} at p < 0.025.

## 3. Endpoint sessions for 80% power, by variance source and rule

Normal model as shipped (d̂ ~ N(δ, σ²), σ = c/(1.96 √fruits)); success when d̂ exceeds the largest of the thresholds of the rule:
(i) c/√n; (ii) max(3 pp, c/√n, c_perm/√n). Sessions = fruits × 104/103, as shipped.

{md(t_short)}
Full table (`planning_numbers.csv`):

{md(t_plan)}
- **Variance source.** With the variability of the contrast proposed for confirmation (R6 − CDR-RO) the requirement under rule (i) for +7 pp is
  {p_r6i.sessions_80pct:.0f} sessions instead of {p_i.sessions_80pct:.0f} ({p_r6i.ratio_to_shipped_F1_rule_i:.2f}×); with F3 − CDR-RO it is {pl('F3 - CDR-RO', 'ci_excl0', 7).sessions_80pct:.0f} ({pl('F3 - CDR-RO', 'ci_excl0', 7).ratio_to_shipped_F1_rule_i:.2f}×).
- **Rule.** The complete criterion with one primary contrast adds {100 * (re_min - 1):.1f}–{100 * (re_max - 1):.1f}% to rule (i) (F1: {p_i.sessions_80pct:.0f} → {p_f1ii.sessions_80pct:.0f}; R6: {p_r6i.sessions_80pct:.0f} → {p_ii.sessions_80pct:.0f}).
  The binding condition is the permutation test; the 3 pp minimum never binds at 80% power for gains of 5 pp or more
  (rule "(i) + gain ≥ 3 pp" gives {'the same numbers as' if g3_same else 'numbers different from'} rule (i)). If two primary contrasts were registered (Holm), the
  requirement would be {100 * (h2_min - 1):.0f}–{100 * (h2_max - 1):.0f}% above rule (i).
- **Both together.** For the comparison proposed for confirmation under the complete criterion: +5 pp {pl(r6, 'complete', 5).sessions_80pct:.0f}, +7 pp **{p_ii.sessions_80pct:.0f}**
  (interval from the variability {p_ii.sessions_80pct_c_lo:.0f}–{p_ii.sessions_80pct_c_hi:.0f}), +10 pp {pl(r6, 'complete', 10).sessions_80pct:.0f} endpoint sessions; {p_ii.ratio_to_shipped_F1_rule_i:.2f}× the numbers tabulated so far.
  Enrolment at 10% attrition for +7 pp: {int(p_ii.enrolment_10pct_attrition)} fruits (protocol so far: {int(p_i.enrolment_10pct_attrition)}).
- **Uncertainty of the variability.** The 95% resampling interval of each constant changes the requirement by more than the choice between the
  three sources: for F1, rule (i), +7 pp it is {p_i.sessions_80pct_c_lo:.0f}–{p_i.sessions_80pct_c_hi:.0f} sessions.

## 4. Power of the sizes tabulated so far (normal model)

{md(t_ts)}
The 401 sessions planned for +7 pp have power {t401_f1.power_ci_excl0:.3f} under the shipped assumptions (F1 variability, rule (i)) and {t401_r6.power_complete:.3f} with the
variability of R6 − CDR-RO under the complete criterion ({t401_r6.power_ci_excl0:.3f} under rule (i)).

## 5. Simulation with the registered computation

Each simulated harvest is evaluated with the point gain, the 2,000-resample fruit-cluster percentile bootstrap and the 20,000-permutation
test, with the definitions of `evaluate.paired` (random draws generated differently, see DEVIATIONS.md); {INFO['replicates_per_cell']:,} harvests per cell, {len(INFO['fracs_simulated'])} sizes ({int(SIM.n_fruits.min())}–{int(SIM.n_fruits.max())} fruits), three sources, three gains
({n_rep:,} evaluations). Gains are imposed as in the shipped script, by flipping predictions of the source arm:

{md(t_cand)}
Power for +7 pp under the complete criterion:

{md(t_sim7)}
- Simulated minus model power over all {len(S)} cells: rule (i) {S.gap_i.min():+.3f} to {S.gap_i.max():+.3f}, rule (ii) {S.gap_ii.min():+.3f} to {S.gap_ii.max():+.3f}
  (R6 source, rule (ii): {S[S.variance_source == r6].gap_ii.min():+.3f} to {S[S.variance_source == r6].gap_ii.max():+.3f}; a negative value means that the model is optimistic).
- The simulated requirement (probit regression of success on √fruits, column "simulation" above) is {simrat.min():.2f}–{simrat.max():.2f} times the model
  requirement; for R6, complete criterion, +7 pp: {p_ii.sim_sessions_80pct:.0f} [{p_ii.sim_sessions_80pct_lo:.0f}, {p_ii.sim_sessions_80pct_hi:.0f}] sessions against {p_ii.sessions_80pct:.0f}. All simulated requirements lie {'inside' if sim_in else 'partly outside'} the simulated range of sizes.
- Standard deviation of the simulated gain / model σ: {S.sd_ratio.min():.3f}–{S.sd_ratio.max():.3f}; mean simulated half-width / model half-width: {S.hw_ratio.min():.3f}–{S.hw_ratio.max():.3f}.
- Of the {n_rep:,} evaluations, the upper bound of the interval was below zero in {n_up}; {n_g3} passed the interval and failed the 3 pp minimum;
  {n_perm:,} passed both and failed the permutation test.
- Against the shipped simulation (F1 source, rule of the shipped simulation, coinciding sizes):

{md(t_sv)}
## 6. Portability (Reviewer 4)

- `src/protocol/power_analysis.py`: the comment line, the three reads from absolute paths (lines 217–219 at v2.3.2) and the blank line after them
  are deleted; nothing else is changed. The three re-read tables were not used afterwards: the figure is drawn from objects computed
  earlier in the script from `results/round5/probe_sessions.parquet`, `results/session_table.csv` and `results/v21/lobo_cnn_sessions.parquet`.
- Scan of the {nfiles} text files under `src/`, `run_all.sh` and `Makefile` (`path_scan.csv`): absolute machine-specific paths (class A) {A_before} lines
  before, {A_after} after.

{md(t_scan)}
  Lines of class B (home-relative default) and C (layout assumption) that are listed and kept:

{md(kept)}
  `src/foundation/extract_r5.py` is the extraction script of the GPU host; its md5 is recorded in `docs/round5/emb_md5_list.txt`, so it is
  left byte-identical. The class-C scripts expect the repository as a directory named `durian_ripeness_repo`; none of them is called by `run_all.sh`.
- Guarded run (`guard_runs.csv`): the planning script is executed with `pandas.read_csv` / `read_parquet` refusing every path outside the
  repository, as on a machine that has only the repository.

{md(t_guard)}
  The v2.3.2 version writes the two CSV files and then stops at line 217 before any figure is written (`ANCHOR=1 bash run_all.sh` runs under
  `set -e` and stops there). The fixed version completes, reads three files, all inside the repository, regenerates `power_analysis.csv` and
  `power_halfwidth_scaling.csv` identically (`guard_compare.txt`: max |diff| = 0) and the PNG pixel-identically.

## 7. Statements required by the plan (RA4 has no conditional wording rule)

1. The variance estimate of the shipped illustration comes from F1 − CDR-RO (round-5 probability-mean foundation fusion against the
   protocol-gated classifier), not from the contrast proposed for confirmation.
2. The shipped requirements implement rule (i) only (lower bound of the 95% interval above zero); the shipped simulation adds the 3 pp minimum;
   neither includes the permutation test of the complete criterion.
3. With the variability of R6 − CDR-RO and the complete criterion the fruit-level requirement for +7 pp is {p_ii.sessions_80pct:.0f} endpoint sessions
   ({p_ii.sessions_80pct_c_lo:.0f}–{p_ii.sessions_80pct_c_hi:.0f}) instead of {p_i.sessions_80pct:.0f}; the planned {p_i.sessions_80pct:.0f} sessions have power {t401_r6.power_complete:.2f} instead of {t401_f1.power_ci_excl0:.2f}.
4. Between-harvest variation remains outside this calculation (`src/protocol/harvest_scenarios.py`, Table D5); all numbers are fruit-level lower bounds.

## 8. Limitations

- The variability is estimated from 103 fruits of three batches; its 95% resampling interval (about ±{100 * (kk.loc[r6].c_hi - kk.loc[r6].c_lo) / 2 / kk.loc[r6].c_halfwidth:.0f}% for R6) moves the requirement more than
  the choice of source, and the ratio between sources has an interval that includes 1.
- R6 was selected post hoc on the same sessions (round 6); its observed gain is not used here, only the spread of its paired difference.
- Fruits are resampled within the three existing batches: no between-harvest, between-orchard or between-camera variance. A confirmatory study
  with several harvests needs more (Section 5.5 of the protocol).
- The normal model treats the bootstrap half-width/1.96 as the sampling standard deviation and the percentile interval as symmetric; the
  simulation shows deviations of up to {max(abs(S.gap_ii.min()), abs(S.gap_ii.max())):.3f} in power.
- In the simulation the imposed gains differ slightly from the targets (table in Section 5), and imposing a gain by flipping predictions changes
  the discordance structure of the source (up to {int(CA.predictions_flipped_max.max())} of 104 predictions for F3 at +10 pp).
- One endpoint session per fruit is assumed (104/103), as in the shipped calculation.
- The protocol text (`docs/protocol/PROTOCOL_new_harvest.md`, `power_analysis_methods.md`) and `docs/protocol/power_analysis.csv` are not changed by
  this track; they still state 401 sessions and 446 fruits.

## 9. Files and regeneration

`contrast_check.csv`, `halfwidth_scaling.csv`, `scaling_constants.csv`, `planning_numbers.csv`, `power_at_tabulated_sizes.csv`,
`power_simulation.csv`, `power_simulation_replicates.parquet`, `simulation_candidates.csv`, `shipped_vs_new_simulation.csv`, `run_info.json`,
`path_scan.csv`, `path_scan_summary.csv`, `guard_runs.csv`, `guard_compare.txt`, `Figure6_power_sensitivity.png/.pdf`, `Figure6_caption.md`,
`DEVIATIONS.md`.

```
OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore DURIAN_INTERMEDIATE=intermediate_common python src/revision1/portability_check.py scan
python src/revision1/portability_check.py guard          # about 2 min
python src/revision1/power_sensitivity.py                # about 25 min
python src/revision1/power_figure.py && python src/revision1/power_summary.py
REV1_POWER=1 bash run_all.sh                             # the same after the default stages, compared with the shipped tables
```

Rerun from an empty output directory (the RA4 block of `run_all.sh`, compared with `src/audit/compare_tables.py`):

```
{rerun}
```
"""
open(f"{OUT}/RESULTS_SUMMARY.md", "w").write(txt)
print(len(txt), "characters written")
