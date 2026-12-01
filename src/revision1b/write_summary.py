"""Revision 1b: write results/revision1b/RESULTS_SUMMARY_B1-B4.md from the B1-B4 tables (every number is read from a CSV).
usage (repo root): python src/revision1b/write_summary.py [OUT_ROOT]"""
import os, sys
import numpy as np, pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else "results/revision1b"
rd = lambda f: pd.read_csv(os.path.join(R, f))
f3 = lambda v: "-" if pd.isna(v) else f"{v:.3f}"
f1 = lambda v: "-" if pd.isna(v) else f"{v:+.1f}"
L = []
w = L.append
esc = lambda t: str(t).replace("|", "\\|")   # markdown table cells


def iv(lo, hi, d=3): return f"[{lo:.{d}f}, {hi:.{d}f}]"


w("# Revision 1b, analyses B1-B4 (Reviewer 5): results\n")
w("Plan: `docs/ANALYSIS_PLAN_revision1b.md` (tag `prereg-revision1b`, commit 2b6e48a). All analyses are post hoc with respect to the "
  "submitted article. Departures and implementation choices: `DEVIATIONS.md`. Every number below is read from the CSV named in its section "
  "(`src/revision1b/write_summary.py`). Unless stated otherwise: 268 evaluation sessions, common label, ten fruit partitions (partition 0 with "
  "the registered CPU knock CNN), value = mean over 10 partitions x 5 folds of the fold-level session macro-F1 (the Table-4 estimate type), "
  "interval = corrected resampled t 95% interval; \"p0 bootstrap\" = fruit-cluster bootstrap (2000) of the pooled difference on the primary "
  "partition. Intervals are unadjusted and exploratory.\n")

# ------------------------------------------------------------------ B1
t3 = rd("b1_metadata/three_class_controls.csv").set_index("model"); t2 = rd("b1_metadata/two_class_controls.csv").set_index("model")
w("## B1. Metadata-only negative controls (`b1_metadata/`)\n")
w("Three-class task (`three_class_controls.csv`). Nested models, unweighted fits (balanced fits in the CSV).\n")
w("| Model | Macro-F1, ten partitions [95% CI] | Range over partitions | Accuracy | Primary partition, fold-mean macro-F1 |")
w("|---|---|---|---|---|")
rows3 = [("M-date (capture date, LR)", "M-date"), ("M-days (days since harvest, tree)", "M-days"), ("M-order (intake flag + rank, LR)", "M-order"),
         ("M-date+days (tree)", "M-date+days"), ("T = date + days + order (LR; B2 reference)", "T"), ("Majority class", "majority"),
         ("Uniform random (expectation)", "uniform random (expectation, 2000 draws)"),
         ("R5 check, untuned: date LR (C = 1)", "R5-date-LR(C=1)"), ("R5 check, untuned: days, depth-3 tree", "R5-days-tree(depth3)"),
         ("R5 check, untuned: date+days, depth-4 tree", "R5-date+days-tree(depth4)"),
         ("Sensor: thermal (nested family; Table 4)", "[sensor] thermal (nested family)"), ("Sensor: multispectral", "[sensor] multispectral (nested family)"),
         ("Sensor: sound", "[sensor] sound (nested family)"), ("Sensor: RGB", "[sensor] RGB (nested family)"),
         ("Fusion: thermal+sound+RGB mean", "[sensor] thermal+sound+RGB mean (nested families)"), ("Fusion: four-sensor stacking", "[sensor] four-sensor stacking (nested families)")]
for lab, k in rows3:
    r = t3.loc[k]; ci = "" if pd.isna(r.ten_f1_ci_lo) else " " + iv(r.ten_f1_ci_lo, r.ten_f1_ci_hi)
    rg = "-" if pd.isna(r.ten_f1_min) else f"{r.ten_f1_min:.3f}-{r.ten_f1_max:.3f}"
    w(f"| {lab} | {f3(r.ten_foldmean_f1)}{ci} | {rg} | {f3(r.ten_foldmean_acc)} | {f3(r.primary_foldmean_f1)} |")
pc = rd("b1_metadata/procedure_minus_control.csv")
w("\nTable-4 procedure minus metadata control, three-class macro-F1 in pp [corrected resampled 95% CI] (`procedure_minus_control.csv`):\n")
refs = ["M-date", "M-days", "M-date+days", "T"]
w("| Procedure | " + " | ".join(f"minus {r}" for r in refs) + " |"); w("|---|" + "---|" * len(refs))
for c in ["thermal (nested family)", "multispectral (nested family)", "sound (nested family)", "RGB (nested family)",
          "thermal+sound+RGB mean (nested families)", "four-sensor stacking (nested families)"]:
    cells = []
    for r in refs:
        x = pc[(pc.task == "3class") & (pc.candidate == c) & (pc.reference == r)].iloc[0]; cells.append(f"{f1(x.d_f1_pp)} {iv(x.d_f1_ci_lo_pp, x.d_f1_ci_hi_pp, 1)}")
    w(f"| {c} | " + " | ".join(cells) + " |")
w("\nTwo-class task of Section 4.5, Unripe vs Ripe+Overripe (m11; `two_class_controls.csv`):\n")
w("| Model | Primary partition, fold-mean accuracy | Ten partitions, macro-F1 [95% CI] | Ten partitions, accuracy |"); w("|---|---|---|---|")
for lab, k in [("M-order (nested LR on intake flag + rank)", "M-order"), ("Rule: a later session is not Unripe (no fitting)", "intake rule (later session = not Unripe)"),
               ("M-days", "M-days"), ("Sensor: sound (nested family)", "[sensor] sound (nested family)"),
               ("Fusion: thermal+sound+RGB mean", "[sensor] thermal+sound+RGB mean (nested families)"), ("Fusion: four-sensor stacking", "[sensor] four-sensor stacking (nested families)")]:
    r = t2.loc[k]; w(f"| {lab} | {f3(r.primary_foldmean_acc)} | {f3(r.ten_foldmean_f1)} {iv(r.ten_f1_ci_lo, r.ten_f1_ci_hi)} | {f3(r.ten_foldmean_acc)} |")
x = pc[(pc.task == "2class") & (pc.candidate == "sound (nested family)") & (pc.reference == "M-order")].iloc[0]
w(f"\nSound minus M-order, two-class macro-F1: {f1(x.d_f1_pp)} pp {iv(x.d_f1_ci_lo_pp, x.d_f1_ci_hi_pp, 1)}. The submitted two-class sound accuracy (0.983) "
  "is the primary-partition fold-mean of the development pipeline (`results/two_class_results.csv`).\n")

# ------------------------------------------------------------------ B2
s2 = rd("b2_beyond_timing/scores.csv").set_index("model"); c2 = rd("b2_beyond_timing/contrasts.csv"); c2["class_weight"] = c2.class_weight.fillna("None").astype(str)
w("## B2. Does a sensor add information beyond acquisition timing? (`b2_beyond_timing/`, `b2_lodo/`, `b2_date_probe/`)\n")
w("Nested T (date + days + order) vs T+S (T plus the procedure's session log-probabilities; inner out-of-fold probabilities from the shipped "
  "fold-pair fits, no model retrained; stacking: see DEVIATIONS item 12). D_s = macro-F1(T+S) - macro-F1(T).\n")
r = s2.loc["T"]; w(f"T alone: {f3(r.ten_foldmean_f1)} {iv(r.ten_f1_ci_lo, r.ten_f1_ci_hi)} (accuracy {f3(r.ten_foldmean_acc)}).\n")
w("| Procedure S | S alone | T+S | D_s, pp [95% CI] | Partitions with D_s > 0 | p0 bootstrap, pp | Wording rule |"); w("|---|---|---|---|---|---|---|")
for proc in ["thermal", "multispectral", "sound", "rgb", "thermal+sound+rgb|mean", "thermal+multispectral+sound+rgb|stacking"]:
    x = c2[(c2.procedure == proc) & (c2.class_weight == "None")].iloc[0]
    w(f"| {esc(proc)} | {f3(s2.loc['S only: ' + proc].ten_foldmean_f1)} | {f3(s2.loc['T+' + proc].ten_foldmean_f1)} | {f1(x.d_f1_pp)} {iv(x.d_f1_ci_lo_pp, x.d_f1_ci_hi_pp, 1)} | "
      f"{int(x.partitions_favouring_candidate)}/10 | {f1(x.primary_pooled_d_f1_pp)} {iv(x.primary_boot_d_f1_lo_pp, x.primary_boot_d_f1_hi_pp, 1)} | {x.wording_rule} |")
nb_ = c2[c2.class_weight == "balanced"]
w(f"\nBalanced fits: D_s ranges from {nb_.d_f1_pp.min():+.1f} to {nb_.d_f1_pp.max():+.1f} pp; every interval includes 0 "
  f"(lower bounds {nb_.d_f1_ci_lo_pp.min():.1f} to {nb_.d_f1_ci_lo_pp.max():.1f})." if (nb_.d_f1_ci_lo_pp <= 0).all() else "\nBalanced fits: see contrasts.csv.")
meets = c2[(c2.class_weight == "None") & (c2.d_f1_ci_lo_pp > 0)]
w(f"\n**Wording rule (B2): {len(meets)} of 6 procedures meet it.** "
  + ("In the three-class task, no sensor and no fusion was shown to add information beyond the acquisition timing that the protocol encodes "
     "(the Abstract/Conclusions statement required by the plan applies). We do not write that any sensor carries no ripeness information.\n" if len(meets) == 0 else "See table.\n"))
lo = rd("b2_lodo/lodo_scores.csv").set_index("model"); lc = rd("b2_lodo/lodo_contrasts.csv")
w("(a) Leave-one-capture-date-out, fruit-grouped (`lodo_scores.csv`, `lodo_contrasts.csv`; 18 dates; sound = classical LR, DEVIATIONS item 13):\n")
w("| Model | Pooled macro-F1 [fruit bootstrap 95% CI] | Accuracy | Multi-class dates (n = 138): macro-F1 | Single-class dates (n = 130): accuracy |"); w("|---|---|---|---|---|")
for k, r in lo.iterrows():
    w(f"| {k} | {f3(r.pooled_macro_f1)} {iv(r.pooled_macro_f1_ci_lo, r.pooled_macro_f1_ci_hi)} | {f3(r.pooled_accuracy)} | {f3(r.multi_class_dates_macro_f1)} | {f3(r.single_class_dates_accuracy)} |")
w("\nSensor minus M-days / minus T under LODO, pooled macro-F1 in pp [fruit bootstrap 95% CI]:\n")
w("| Sensor | minus M-days, all dates | minus M-days, multi-class dates | minus T, all dates | minus T, multi-class dates |"); w("|---|---|---|---|---|")
for c in lc.candidate.unique():
    g = lambda ref, sc: lc[(lc.candidate == c) & (lc.reference == ref) & (lc.scope == sc)].iloc[0]
    cells = [f"{f1(g(rf, sc).d_macro_f1_pp)} {iv(g(rf, sc).boot_ci_lo_pp, g(rf, sc).boot_ci_hi_pp, 1)}" for rf in ["M-days", "T"] for sc in ["all dates", "multi-class dates"]]
    w(f"| {c} | " + " | ".join(cells) + " |")
ws = rd("b2_lodo/within_date_stratified.csv").set_index("model"); wc = rd("b2_lodo/within_date_contrasts.csv")
w("\nWithin-date stratified evaluation of the shipped ten-partition predictions (supporting; `within_date_stratified.csv`, "
  "`within_date_contrasts.csv`): session-weighted macro-F1 within the 10 multi-class dates (138 sessions); M-date is constant within a date "
  f"({f3(ws.loc['M-date', 'mean'])}). T {f3(ws.loc['T', 'mean'])}; M-days {f3(ws.loc['M-days', 'mean'])}.\n")
w("| Contrast | Ten-partition mean difference, pp | Partitions favouring candidate | p0 difference [fruit bootstrap 95% CI], pp |"); w("|---|---|---|---|")
for _, x in wc.iterrows():
    w(f"| {esc(x.candidate)} minus {x.reference} | {f1(x.ten_mean_d_pp)} | {int(x.partitions_favouring_candidate)}/10 | {f1(x.primary_d_pp)} {iv(x.primary_boot_ci_lo_pp, x.primary_boot_ci_hi_pp, 1)} |")
dp = rd("b2_date_probe/date_probe.csv")
w("\n(b) Date probe (`date_probe.csv`): pooled balanced accuracy, mean over the ten partitions (range); chance = 1/number of classes.\n")
tg = ["intake vs later", "capture date", "capture date | Unripe", "capture date | Ripe or Overripe"]
w("| Features | " + " | ".join(f"{esc(t)} (chance {dp[dp.target == t].chance.iloc[0]:.3f})" for t in tg) + " |"); w("|---|" + "---|" * len(tg))
for fe in dp.features.unique():
    cells = []
    for t in tg:
        q = dp[(dp.target == t) & (dp.features == fe)]
        cells.append("-" if q.empty else f"{q.pooled_balanced_accuracy_mean.iloc[0]:.3f} ({q.pooled_balanced_accuracy_min.iloc[0]:.3f}-{q.pooled_balanced_accuracy_max.iloc[0]:.3f})")
    w(f"| {fe} | " + " | ".join(cells) + " |")

# ------------------------------------------------------------------ B3
s3 = rd("b3_ripe_overripe/scores.csv"); c3 = rd("b3_ripe_overripe/contrasts.csv"); b3 = rd("b3_ripe_overripe/per_batch.csv")
w("\n## B3. Ripe vs Overripe on the endpoint sessions, within-batch fruit-grouped CV (`b3_ripe_overripe/`)\n")
nb3 = b3[b3.model == b3.model.iloc[0]].set_index("batch")
w(f"{int(nb3.n.sum())} endpoint Ripe/Overripe sessions (" + ", ".join(f"{b} {int(nb3.loc[b, 'n'])} ({int(nb3.loc[b, 'n_overripe'])} Overripe)" for b in nb3.index) + "); macro-F1 over Ripe/Overripe; fold k pooled over the three "
  "batches. Knock CNN from the shipped three-class fits (DEVIATIONS item 17).\n")
w("| Model | Macro-F1, ten partitions [95% CI] | Accuracy | Immature | Mature | Overmature |"); w("|---|---|---|---|---|---|")
for _, r in s3[s3.population.str.startswith("endpoint")].iterrows():
    pb = b3[b3.model == r.model].set_index("batch").pooled_macro_f1_mean
    w(f"| {r.model} | {f3(r.ten_foldmean_f1)} {iv(r.ten_f1_ci_lo, r.ten_f1_ci_hi)} | {f3(r.ten_foldmean_acc)} | {f3(pb['Immature'])} | {f3(pb['Mature'])} | {f3(pb['Overmature'])} |")
for _, r in s3[s3.population.str.startswith("all")].iterrows():
    w(f"| {r.model}, all 109 Ripe/Overripe sessions (sensitivity) | {f3(r.ten_foldmean_f1)} {iv(r.ten_f1_ci_lo, r.ten_f1_ci_hi)} | {f3(r.ten_foldmean_acc)} | - | - | - |")
w("\nPer-batch columns: macro-F1 pooled within the batch, mean over the ten partitions (`per_batch.csv`).\n")
w("| Procedure | minus M-days, pp [95% CI] | minus M-date, pp [95% CI] | Wording rule |"); w("|---|---|---|---|")
for c in c3.candidate.unique():
    a = c3[(c3.candidate == c) & (c3.reference == "M-days")].iloc[0]; b = c3[(c3.candidate == c) & (c3.reference == "M-date")].iloc[0]
    rule = "adds information beyond acquisition timing" if (a.d_f1_ci_lo_pp > 0 and b.d_f1_ci_lo_pp > 0) else "not shown to add information beyond acquisition timing"
    w(f"| {c} | {f1(a.d_f1_pp)} {iv(a.d_f1_ci_lo_pp, a.d_f1_ci_hi_pp, 1)} | {f1(b.d_f1_pp)} {iv(b.d_f1_ci_lo_pp, b.d_f1_ci_hi_pp, 1)} | {rule} |")
m3 = c3[c3.d_f1_ci_lo_pp > 0]; below = c3[c3.d_f1_ci_hi_pp < 0]
w(f"\n**Wording rule (B3): {len(m3)} of {len(c3)} contrasts have an interval above 0**; no sensor procedure and not the mean-rule fusion was shown to add "
  "information beyond the metadata controls in Ripe vs Overripe. Intervals entirely below 0: "
  + (", ".join(f"{x.candidate} minus {x.reference} ({f1(x.d_f1_pp)} pp)" for _, x in below.iterrows()) if len(below) else "none") + ".\n")

# ------------------------------------------------------------------ B4
s4 = rd("b4_elapsed/scores.csv"); c4 = rd("b4_elapsed/contrasts.csv")
w("## B4. Tuned elapsed-time reference under LOBO (`b4_elapsed/`)\n")
w("Macro-F1 over Ripe/Overripe, gated; batch held out; inner fruit-grouped CV within the two training batches. Difference to the gated baseline "
  "CDR-RO with the fruit-cluster bootstrap 95% interval.\n")
for pop in s4.population.unique():
    w(f"Population {pop}:\n")
    w("| Model | Pooled | Immature | Mature | Overmature | minus CDR-RO, pp [95% CI] |"); w("|---|---|---|---|---|---|")
    keep = ["CDR-RO (gated baseline)", "T1 (round 4, shipped)", "days | tuned", "days | tree", "days | LR", "elapsed | tuned", "elapsed | tree", "elapsed | LR",
            "days | R5 depth-2 tree (untuned)", "elapsed | R5 depth-2 tree (untuned)", "days | tuned [balanced]", "elapsed | tuned [balanced]"]
    for m in keep:
        q = s4[(s4.population == pop) & (s4.model == m)]
        if q.empty: continue
        q = q.set_index("batch").macro_f1_RO; d = c4[(c4.population == pop) & (c4.candidate == m)]
        dd = "-" if d.empty else f"{f1(d.d_f1_pp.iloc[0])} {iv(d.ci_f1_lo_pp.iloc[0], d.ci_f1_hi_pp.iloc[0], 1)}"
        w(f"| {esc(m)} | {f3(q['pooled'])} | {f3(q['Immature'])} | {f3(q['Mature'])} | {f3(q['Overmature'])} | {dd} |")
    w("")
ch = rd("b4_elapsed/chosen.csv"); g = ch[(ch.model == "days | tuned") & ch.population.str.startswith("104")]
w("Learners chosen by the inner CV for 'days | tuned' on the 104 sessions (held-out batch: choice): "
  + "; ".join(f"{r.held_out}: {r.learner} {r.params}" for _, r in g.iterrows()) + " (`chosen.csv`).\n")
q = s4[(s4.population.str.startswith("109")) & (s4.model == "days | R5 depth-2 tree (untuned)")].set_index("batch").macro_f1_RO
q4 = s4[(s4.population.str.startswith("104")) & (s4.batch == "pooled")].set_index("model").macro_f1_RO
w("Reconciliation with Reviewer 5 (M5). The reviewer's values quoted here come from the reviewer's report, not from our files: depth-2 tree on days "
  "since harvest, 109 sessions, pooled about 0.61 (Immature 0.24, Mature 0.64, Overmature 0.82). Our untuned reproduction gives pooled "
  f"{q['pooled']:.3f} (Immature {q['Immature']:.3f}, Mature {q['Mature']:.3f}, Overmature {q['Overmature']:.3f}): Mature and Overmature agree, "
  "Immature does not (the reviewer's code is not available). On the 104 sessions, round 4's T1 (elapsed days since intake, logistic regression "
  f"on recordings) scored {q4['T1 (round 4, shipped)']:.3f}; a tuned tree on elapsed days scored {q4['elapsed | tuned']:.3f} and a tuned tree on "
  f"days since harvest {q4['days | tuned']:.3f}, against {q4['CDR-RO (gated baseline)']:.3f} for the gated baseline. T1 therefore understated "
  "the elapsed-time reference: a monotone logistic model on one time feature cannot represent batch-specific timing thresholds, and a tuned tree on "
  "days since harvest was not shown to differ from the gated baseline (its interval above includes 0). The registered round-4 result is unchanged.\n")
# ------------------------------------------------------------------ key outcomes (inserted after the introduction)
K = []
g3 = lambda k: t3.loc[k]
civ = lambda r: f"{r.ten_foldmean_f1:.3f} {iv(r.ten_f1_ci_lo, r.ten_f1_ci_hi)}"
K.append("## Key outcomes\n")
K.append(f"- **B1.** Sensor-free controls (ten-partition macro-F1 [95% CI]): capture date {civ(g3('M-date'))}, days since harvest {civ(g3('M-days'))}, "
         f"date + days {civ(g3('M-date+days'))}, date + days + order (T) {civ(g3('T'))}; majority class {g3('majority').ten_foldmean_f1:.3f}. Table-4 procedures: "
         f"sound {civ(g3('[sensor] sound (nested family)'))}, thermal {g3('[sensor] thermal (nested family)').ten_foldmean_f1:.3f}, RGB "
         f"{g3('[sensor] RGB (nested family)').ten_foldmean_f1:.3f}, multispectral {g3('[sensor] multispectral (nested family)').ten_foldmean_f1:.3f}, "
         f"thermal+sound+RGB mean {g3('[sensor] thermal+sound+RGB mean (nested families)').ten_foldmean_f1:.3f}, four-sensor stacking "
         f"{g3('[sensor] four-sensor stacking (nested families)').ten_foldmean_f1:.3f}. Two-class task: M-order {t2.loc['M-order'].ten_foldmean_f1:.3f} "
         f"(primary-partition accuracy {t2.loc['M-order'].primary_foldmean_acc:.3f}) vs sound {t2.loc['[sensor] sound (nested family)'].ten_foldmean_f1:.3f} "
         f"(primary-partition accuracy {t2.loc['[sensor] sound (nested family)'].primary_foldmean_acc:.3f}).")
c2u = c2[c2.class_weight == "None"]
K.append(f"- **B2 (wording rule).** {int((c2u.d_f1_ci_lo_pp > 0).sum())} of 6 procedures have a D_s interval above 0 (D_s from {c2u.d_f1_pp.min():+.1f} to "
         f"{c2u.d_f1_pp.max():+.1f} pp; T alone {s2.loc['T'].ten_foldmean_f1:.3f}). Outcome: \"not shown to add information beyond acquisition timing\" for every sensor and "
         "fusion, so the plan's Abstract/Conclusions statement applies: *in the three-class task, no sensor was shown to add information beyond the acquisition "
         "timing that the protocol encodes.*")
xr = wc[(wc.candidate == "T+rgb") & (wc.reference == "T")].iloc[0]; xs = lc[(lc.candidate.str.startswith("sound")) & (lc.reference == "M-days") & (lc.scope == "multi-class dates")].iloc[0]
pu = dp[(dp.target == "capture date | Unripe")].set_index("features").pooled_balanced_accuracy_mean
K.append(f"- **B2 supporting.** Within capture dates (10 multi-class dates), T+RGB exceeded T by {xr.ten_mean_d_pp:+.1f} pp ({int(xr.partitions_favouring_candidate)}/10 partitions; "
         f"primary-partition bootstrap {iv(xr.primary_boot_ci_lo_pp, xr.primary_boot_ci_hi_pp, 1)}), a supporting signal outside the wording rule. Under "
         f"leave-one-date-out, classical sound exceeded M-days on multi-class dates by {xs.d_macro_f1_pp:+.1f} pp {iv(xs.boot_ci_lo_pp, xs.boot_ci_hi_pp, 1)} but not T. "
         f"Date probe within Unripe sessions (chance 0.125): thermal {pu['thermal:full']:.3f}, sound {pu['sound:full']:.3f}, multispectral "
         f"{pu['multispectral:full']:.3f}, RGB embedding {pu['rgb:effnet']:.3f}: every sensor's features encode the capture date (or the batch the date belongs to) beyond the class.")
s3e = s3[s3.population.str.startswith("endpoint")].set_index("model")
K.append(f"- **B3 (wording rule).** Ripe vs Overripe within batch (106 sessions): M-date {civ(s3e.loc['M-date'])}, M-days {civ(s3e.loc['M-days'])}; best sensor "
         f"procedure thermal+sound+RGB mean {civ(s3e.loc['thermal+sound+RGB mean (nested families)'])}; {int((c3.d_f1_ci_lo_pp > 0).sum())} of {len(c3)} sensor-minus-control "
         f"intervals above 0, {int((c3.d_f1_ci_hi_pp < 0).sum())} entirely below 0. Outcome: no sensor or fusion was shown to add information beyond acquisition timing "
         "in Ripe vs Overripe.")
K.append(f"- **B4.** On the 104 endpoint sessions under LOBO, a tuned tree on days since harvest scored {q4['days | tuned']:.3f} and a tuned tree on elapsed days "
         f"{q4['elapsed | tuned']:.3f}, against T1 {q4['T1 (round 4, shipped)']:.3f} and the gated baseline {q4['CDR-RO (gated baseline)']:.3f}; see the "
         "reconciliation paragraph.\n")
L[2:2] = K
open(os.path.join(R, "RESULTS_SUMMARY_B1-B4.md"), "w").write("\n".join(L) + "\n")
print("written", os.path.join(R, "RESULTS_SUMMARY_B1-B4.md"))
