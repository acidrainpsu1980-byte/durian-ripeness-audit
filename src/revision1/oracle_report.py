"""REVISION 1, RA2: writes RESULTS_SUMMARY.md from the tables of src/revision1/oracle_thresholds.py (every number is read from the CSVs;
the wording rule of docs/ANALYSIS_PLAN_revision1.md is applied to the computed interval, not typed).
usage (repo root): python src/revision1/oracle_report.py [OUT_DIR]      (OUT_DIR default results/revision1/oracle_threshold)
"""
import os, sys, json
import numpy as np, pandas as pd
OUT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("REV1_ORACLE_DIR", "results/revision1/oracle_threshold")
A = pd.read_csv(f"{OUT}/oracle_thresholds_arms.csv"); C = pd.read_csv(f"{OUT}/oracle_thresholds_contrasts.csv")
BB = pd.read_csv(f"{OUT}/oracle_thresholds_by_batch.csv"); D = pd.read_csv(f"{OUT}/oracle_thresholds_bootstrap_draws.csv")
V = json.load(open(f"{OUT}/verification.json")); ai = A.set_index("model"); ci = C.set_index("contrast")
nm = lambda m: m.replace("CDR_RO", "CDR-RO"); f3 = lambda x: f"{x:.3f}"; p1 = lambda x: f"{x:+.1f}"; p2 = lambda x: f"{x:+.2f}"
pp = lambda x: f"{x:.2f}" if 0.005 <= abs(x) < 0.05 else f"{x:.1f}"          # one decimal; two when the value would print as 0.0
iv = lambda lo, hi, f=pp: f"[{f(lo)}, {f(hi)}]".replace("-", "−")
mn = lambda s: s.replace("-", "−") if s[:1] in "+-" else s


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


L = []; w = L.append
kF, kR, kC = "F3 joint optimum - CDR_RO as used", "F3 joint optimum - R6 as used", "F3 joint optimum - CDR_RO joint optimum"
hi = float(ci.loc[kR, "ci_reopt_hi_pp"]); little = hi < 5
P = A[A.in_plan_list]; gap = A.joint_minus_batchwise_pp; n_gap = int((gap > 1e-9).sum())
dR = D[f"d_pp: {kR}"]
w("# RA2 — empirical optimal batch-specific thresholds (revision 1, Reviewer 4 comment 2)\n")
w("Post hoc sensitivity analysis under `docs/ANALYSIS_PLAN_revision1.md` (RA2). The thresholds are chosen with the labels of the held-out "
  "batches; the quantity is **the empirical optimum of batch-specific thresholds, conditional on these scores and labels**. It is a "
  "diagnostic, not a method and not an upper bound.\n")
w("## What was run\n")
w(f"- Population: the {V['n_sessions']} round-4 endpoint sessions ({V['n_fruits']} fruits; {' / '.join(map(str, V['sessions_per_batch']))} sessions in the "
  "Immature / Mature / Overmature batch), leave-one-batch-out scores of every arm as shipped in v2.3.2 (nothing was refitted).")
w("- `src/foundation/posthoc_oracle_headroom.py` (shipped, unchanged) was rerun into `shipped_rerun/`: both tables are byte-identical to "
  "`results/round7/posthoc_oracle_headroom*.csv` (`src/audit/compare_tables.py`: 2/2 identical, max |diff| = 0).")
w("- `src/revision1/oracle_thresholds.py`: candidates per batch = every unique score (Overripe if score ≥ t) plus t = +∞ (all Ripe); the smallest "
  "score gives all Overripe. (a) *batchwise* optimum: each batch's macro-F1 maximized separately, predictions pooled; (b) *joint* optimum: "
  f"exhaustive search over the product of the three candidate sets ({int(ai.loc['F3', 'n_triples']):,} triples for a tie-free arm) for the maximum of the pooled "
  "macro-F1; ties to the first triple in the order Immature, Mature, Overmature with thresholds ascending.")
w(f"- Fruit-cluster bootstrap as `evaluate.paired` ({V['n_boot']:,} resamples, seed {V['seed']}, the same resampling weights; checked by reproducing "
  "its fixed-threshold intervals to 1e-9). Thresholds are re-optimized in every resample for every optimized arm (candidates: the scores "
  "present in the resample, plus +∞). Arms *as used* keep their shipped predictions.")
w(f"- Checks (all passed, `verification.json`): the vectorized joint search equals an explicit triple loop for all {len(V['brute_original'])} arms on the "
  f"original sample (value and thresholds); equals a loop scoring every triple's prediction vector with `sklearn.metrics.f1_score` for "
  f"{', '.join(nm(x['model']) for x in V['brute_sklearn'])}; equals a loop on the materialized resample for the first "
  f"{len(V['brute_resamples']) // 2} resamples of F3 and CDR-RO (optimum, thresholds and their score on the original sample); the v2.3.0 pooled values are "
  f"recomputed to 1e-9 for the {len(V['shipped_v230_recomputed_within_1e9'])} shipped arms.")
w(f"- Arms: {len(P)} in the plan's list (CDR-RO, K1, the {len(V['round5_single_encoder_arms'])} round-5 single-encoder probes, A1ft, F1, F3, R6, R7, R7-nc, R7-ce) and "
  f"{len(A) - len(P)} further arms of the v2.3.0 table ({', '.join(V['extra_arms'])}; not in the plan's list, marked †).\n")

w("## Result 1 — joint versus batchwise optimum\n")
w(f"- The all-Ripe boundary changes **no** batchwise optimum: for all {len(A)} arms the batchwise value with the boundary equals the v2.3.0 value "
  f"(max |diff| = {float((A.batchwise - A.batchwise_v230_observed_scores_only).abs().max()):.1g}); no batchwise optimum sits on a constant-class boundary "
  f"({int((BB.boundary_batchwise != 'none').sum())} of {len(BB)} arm-by-batch cells).")
w(f"- The joint optimum exceeds the batchwise one for {n_gap} of {len(A)} arms (median gap {gap.median():.2f} pp, maximum {gap.max():.2f} pp, "
  f"{nm(A.model[gap.idxmax()])}). At the joint optimum {int((BB.boundary_joint == 'all_Overripe').sum())} arm-by-batch cells are all Overripe and "
  f"{int((BB.boundary_joint == 'all_Ripe').sum())} all Ripe.")
f4 = lambda x: f"{x:.4f}"
w(f"- **F3**: batchwise {f4(ai.loc['F3', 'batchwise'])}, joint {f4(ai.loc['F3', 'joint'])} ({mn(p2(ai.loc['F3', 'joint_minus_batchwise_pp']))} pp; "
  f"{int(ai.loc['F3', 'sessions_changed_joint_vs_batchwise'])} sessions change, {int(ai.loc['F3', 'batches_with_different_threshold'])} batch threshold differs). "
  f"**CDR-RO**: batchwise {f4(ai.loc['CDR_RO', 'batchwise'])}, joint {f4(ai.loc['CDR_RO', 'joint'])} ({mn(p2(ai.loc['CDR_RO', 'joint_minus_batchwise_pp']))} pp; "
  f"{int(ai.loc['CDR_RO', 'sessions_changed_joint_vs_batchwise'])} sessions change).")
bc = BB[BB.model == "CDR_RO"].set_index("batch")
w(f"- A joint optimum can raise the pooled score while lowering the batch scores: for CDR-RO the Overmature batch goes to all Overripe (batch macro-F1 "
  f"{f3(bc.loc['Overmature', 'macro_f1_batchwise'])} → {f3(bc.loc['Overmature', 'macro_f1_joint'])}) and the Immature threshold rises (fraction predicted Overripe "
  f"{bc.loc['Immature', 'frac_overripe_batchwise']:.2f} → {bc.loc['Immature', 'frac_overripe_joint']:.2f}; batch macro-F1 {f3(bc.loc['Immature', 'macro_f1_batchwise'])} → "
  f"{f3(bc.loc['Immature', 'macro_f1_joint'])}). Such a gain comes from the different class proportions of the batches (Overripe "
  f"{' / '.join(f'{v:.2f}' for v in (bc.n_overripe / bc.n).loc[['Immature', 'Mature', 'Overmature']])}), not from the arm's ranking within a batch.")
r6 = V["r6_equals_f3"]
w(f"- R6 and F3 have the same optima (verified, not assumed): same within-batch order = {r6['same_within_batch_order']}, same optimal predictions "
  f"(joint and batchwise) = {r6['same_joint_predictions'] and r6['same_batchwise_predictions']}, max |diff| of the apparent values {r6['max_abs_diff_apparent']:.1g}, "
  f"of all bootstrap quantities {r6['max_abs_diff_bootstrap']:.1g}.\n")
w("Pooled macro-F1 (Ripe, Overripe). *Optimism* = mean over resamples of (score of the resample-optimal thresholds on the resample − their score on "
  "the original sample); *corrected* = apparent − optimism; intervals = 95% percentile intervals of the re-optimized statistic.\n")
rows = []
for _, a in A.iterrows():
    rows.append([nm(a.model) + ("" if a.in_plan_list else " †"), f3(a.macro_f1_as_used), f3(a.batchwise_v230_observed_scores_only), f3(a.batchwise), f3(a.joint),
                 mn(p2(a.joint_minus_batchwise_pp)), int(a.sessions_changed_joint_vs_batchwise), f"{a.joint_optimism_pp:.1f}", f3(a.joint_corrected),
                 iv(a.joint_ci_lo, a.joint_ci_hi, f3), f"{a.batchwise_optimism_pp:.1f}", f3(a.batchwise_corrected), iv(a.batchwise_ci_lo, a.batchwise_ci_hi, f3)])
w(table(["Arm", "As used", "Batchwise, v2.3.0", "Batchwise, both boundaries", "Joint", "Joint − batchwise (pp)", "Sessions changed", "Joint optimism (pp)",
         "Joint corrected", "Joint 95% CI", "Batchwise optimism (pp)", "Batchwise corrected", "Batchwise 95% CI"], rows))
w("\nThresholds of the two arms of the contrasts (score = P(Overripe | Ripe or Overripe); R6 as F3):\n")
rows = [[nm(b.model), b.batch, int(b.n), int(b.n_candidates), f"{b.threshold_batchwise:.4f}", f"{b.threshold_joint:.4f}", f"{b.frac_overripe_batchwise:.2f}",
         f"{b.frac_overripe_joint:.2f}", f3(b.macro_f1_batchwise), f3(b.macro_f1_joint), b.boundary_joint.replace("_", " "), int(b.sessions_changed_joint_vs_batchwise)]
        for _, b in BB[BB.model.isin(["F3", "CDR_RO"])].iterrows()]
w(table(["Arm", "Batch", "n", "Candidates", "Threshold, batchwise", "Threshold, joint", "Fraction Overripe, batchwise", "Fraction Overripe, joint",
         "Batch macro-F1, batchwise", "Batch macro-F1, joint", "Boundary at joint optimum", "Sessions changed"], rows))

w("\n## Result 2 — contrasts with re-optimization in every resample\n")
w("Differences in pooled macro-F1, percentage points. *Re-optimized 95% CI*: percentile interval, thresholds re-optimized in every resample. "
  "*Corrected*: difference of the optimism-corrected values (an arm as used has no optimism). *Fixed-threshold CI*: the optimal predictions held "
  "fixed (the v2.3.0 treatment; for comparison only). *v2.3.0*: the shipped row (batchwise optimum without the all-Ripe boundary, thresholds fixed).\n")


def crow(k):
    c = ci.loc[k]
    return [mn(k.replace("CDR_RO", "CDR-RO").replace(" - ", " − ")), mn(p1(c.d_f1_pp)), iv(c.ci_reopt_lo_pp, c.ci_reopt_hi_pp), mn(p1(c.boot_mean_pp)), f"{c.optimism_candidate_pp:.1f}",
            f"{c.optimism_reference_pp:.1f}", mn(p1(c.d_f1_optimism_corrected_pp)), iv(c.ci_fixed_lo_pp, c.ci_fixed_hi_pp), f"{mn(p1(c.v230_d_f1_pp))} {iv(c.v230_ci_fixed_lo_pp, c.v230_ci_fixed_hi_pp)}"]


H = ["Contrast", "Apparent", "Re-optimized 95% CI", "Bootstrap mean", "Optimism, candidate", "Optimism, reference", "Corrected", "Fixed-threshold 95% CI", "v2.3.0 (fixed)"]
w("**The three contrasts of the plan (joint optimum):**\n"); w(table(H, [crow(k) for k in [kF, kR, kC]]))
w("\n**The same contrasts with the batchwise optimum, and the other rows of the v2.3.0 table (not in the plan; for continuity):**\n")
w(table(H, [crow(k) for k in C.contrast if k not in (kF, kR, kC)]))
w("")
w(f"- F3 joint optimum − R6 as used: the difference is ≥ 0 in every resample by construction (R6 thresholds the same within-batch ranking, so its "
  f"predictions are one of the candidate triples; minimum over resamples {dR.min():.2f} pp, {100 * float((dR > 1e-9).mean()):.1f}% of resamples > 0). The lower "
  f"limit of that interval ({ci.loc[kR, 'ci_reopt_lo_pp']:.1f} pp) is therefore not evidence of headroom. The re-optimized statistic is biased upward "
  f"(bootstrap mean {ci.loc[kR, 'boot_mean_pp']:.1f} pp against the apparent {ci.loc[kR, 'd_f1_pp']:.1f} pp); after the optimism correction the F3 optimum "
  f"({f3(ai.loc['F3', 'joint_corrected'])}) is {abs(ci.loc[kR, 'd_f1_optimism_corrected_pp']):.1f} pp "
  f"{'below' if ci.loc[kR, 'd_f1_optimism_corrected_pp'] < 0 else 'above'} R6 as used ({f3(ai.loc['R6', 'macro_f1_as_used'])}).")
w(f"- Against the v2.3.0 text: F3 pooled {f3(ai.loc['F3', 'batchwise_v230_observed_scores_only'])} (v2.3.0, batchwise) → {f3(ai.loc['F3', 'joint'])} (joint); "
  f"over CDR-RO as used {mn(p1(ci.loc[kF, 'v230_d_f1_pp']))} {iv(ci.loc[kF, 'v230_ci_fixed_lo_pp'], ci.loc[kF, 'v230_ci_fixed_hi_pp'])} → "
  f"{mn(p1(ci.loc[kF, 'd_f1_pp']))} {iv(ci.loc[kF, 'ci_reopt_lo_pp'], ci.loc[kF, 'ci_reopt_hi_pp'])}; over R6 as used "
  f"{mn(p1(ci.loc[kR, 'v230_d_f1_pp']))} {iv(ci.loc[kR, 'v230_ci_fixed_lo_pp'], ci.loc[kR, 'v230_ci_fixed_hi_pp'])} → "
  f"{mn(p1(ci.loc[kR, 'd_f1_pp']))} {iv(ci.loc[kR, 'ci_reopt_lo_pp'], ci.loc[kR, 'ci_reopt_hi_pp'])}; over CDR-RO at its own optimum "
  f"{mn(p1(ci.loc[kC, 'v230_d_f1_pp']))} {iv(ci.loc[kC, 'v230_ci_fixed_lo_pp'], ci.loc[kC, 'v230_ci_fixed_hi_pp'])} → "
  f"{mn(p1(ci.loc[kC, 'd_f1_pp']))} {iv(ci.loc[kC, 'ci_reopt_lo_pp'], ci.loc[kC, 'ci_reopt_hi_pp'])} (joint optimum for both arms; the point estimate falls because the "
  f"joint search raises CDR-RO by {ai.loc['CDR_RO', 'joint_minus_batchwise_pp']:.2f} pp and F3 by {ai.loc['F3', 'joint_minus_batchwise_pp']:.2f} pp).\n")

w("## Wording rule (plan, applied literally)\n")
w("- The quantity is called \"the empirical optimum of batch-specific thresholds, conditional on these scores and labels\", not an upper bound.")
w(f"- Upper limit of the re-optimized 95% interval of (F3 joint optimum − R6 as used) = **{hi:.2f} pp**, which is "
  f"{'below' if little else 'not below'} 5 pp. " +
  ("\"Little headroom remains above the anchored fusion\" may be written." if little else
   "**\"Little headroom remains above the anchored fusion\" is not written; the headroom above the anchored fusion is described as not resolved.**") + "\n")

w("## Limitations\n")
w(f"- Conditional on these scores and these {V['n_sessions']} evaluation labels: one season, three batches, {min(V['sessions_per_batch'])}–{max(V['sessions_per_batch'])} endpoint sessions per batch. A different "
  "label policy or a refit changes the scores and with them every optimum.")
w("- The empirical optimum is an in-sample maximum over 3 free thresholds; it overstates what thresholds chosen on such a sample reach on new "
  f"sessions (optimism {A.joint_optimism_pp.min():.1f}–{A.joint_optimism_pp.max():.1f} pp across arms for the joint optimum). The optimism correction "
  f"is itself a bootstrap estimate on the same {V['n_fruits']} fruits and is not an estimate of a population-optimal threshold's performance.")
w("- Percentile intervals of a re-optimized maximum are not bias-corrected: they are centred on the upward-biased bootstrap distribution and, "
  "for an optimum against the same ranking as used (F3 − R6), cannot fall below zero.")
w("- The optimum is over one threshold per batch on a fixed ranking. It bounds nothing about other rankings, other fusion rules, or "
  "thresholds that vary within a batch.")
w("- The bootstrap resamples fruits over the whole population (as the round scripts), not within batch; arms as used are not refitted in "
  "resamples, so training variability is not included.")
w("- Post hoc: requested by a reviewer after all round 1–7 results were known; no registered decision depends on it.\n")
w("## Files\n")
w("- `oracle_thresholds_arms.csv` — per arm: as used, batchwise (v2.3.0 and with both boundaries), joint, joint − batchwise, optimism, corrected values, intervals.")
w("- `oracle_thresholds_by_batch.csv` — per arm and batch: thresholds, fraction predicted Overripe, batch macro-F1 and boundary flags under both optima.")
w("- `oracle_thresholds_contrasts.csv` — contrasts (joint and batchwise) with re-optimized, fixed-threshold and v2.3.0 intervals.")
w("- `oracle_thresholds_bootstrap_draws.csv` — the 2,000 resample values behind the three planned contrasts.")
w("- `verification.json` — brute-force and reproduction checks; `shipped_rerun/` — rerun of the shipped v2.3.0 script.")
w("- `DEVIATIONS.md` — departures from and choices left open by the plan.")
w("- Reproduce (repo root): `bash src/revision1/run_oracle.sh [OUT_DIR]`.")
open(f"{OUT}/RESULTS_SUMMARY.md", "w").write("\n".join(L) + "\n")
print(f"written: {OUT}/RESULTS_SUMMARY.md | wording rule: upper limit {hi:.2f} pp -> {'little headroom' if little else 'headroom not resolved'}")
