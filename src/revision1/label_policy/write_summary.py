"""RA3: write RESULTS_SUMMARY.md from the result tables (every number is read from the CSV/JSON files of $LP_OUT; nothing is typed in).
usage (repo root): python src/revision1/label_policy/write_summary.py            -> $LP_OUT/RESULTS_SUMMARY.md
The prose states the observed outcome; the assertions below fail if a regenerated table no longer supports a sentence."""
import os, sys, json
import numpy as np, pandas as pd
OUT = os.environ.get("LP_OUT", "results/revision1/label_policy"); SETS = ["excl_disputed", "excl_loginc", "excl_harvest"]
NAME = {"excl_disputed": "disputed (12)", "excl_loginc": "+ log-inconsistent (19)", "excl_harvest": "+ harvest signs (34)"}
CELL = {("all", "all"): "all / all (primary policy)", ("all", "without"): "all / without (score-only)", ("without", "without"): "without / without (retrained)",
        ("without", "all"): "without / all"}


def md(df, fmt=None):
    fmt = fmt or {}; cols = list(df.columns); out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join((fmt.get(c, "{}").format(r[c]) if not (isinstance(r[c], float) and np.isnan(r[c])) else "–") for c in cols) + " |")
    return "\n".join(out)


f1 = "{:.1f}".format; f2 = "{:.2f}".format; f3 = "{:.3f}".format
ci = lambda lo, hi: f"[{lo:.1f}, {hi:.1f}]"
pv = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
S = pd.read_csv(f"{OUT}/across_partitions.csv"); C = pd.read_csv(f"{OUT}/partition_fusion_minus_sound.csv"); E = pd.read_csv(f"{OUT}/retraining_effect.csv")
PC = json.load(open(f"{OUT}/partitions_controls.json")); K = pd.read_csv(f"{OUT}/control_summary.csv"); KD = pd.read_csv(f"{OUT}/control_draws.csv")
K3 = pd.read_csv(f"{OUT}/control_shipped_three_draws.csv"); LS = pd.read_csv(f"{OUT}/lobo_scores.csv"); LC = pd.read_csv(f"{OUT}/lobo_contrasts.csv")
LP = pd.read_csv(f"{OUT}/lobo_population.csv"); LI = json.load(open(f"{OUT}/lobo_controls.json"))["identity"]; LK = pd.read_csv(f"{OUT}/lobo_control_summary.csv")
F3I = json.load(open(f"{OUT}/f3_identity.json")); CI_ = json.load(open(f"{OUT}/cnn_identity.json")); FI = pd.read_csv(f"{OUT}/fits_identity.csv")
RR = json.load(open(f"{OUT}/cnn_rerun_check.json")) if os.path.exists(f"{OUT}/cnn_rerun_check.json") else None
ident = PC["identity"]; rule = PC["wording_rule"]
T = S[S.manifest == "ten_gpu"]; g = lambda s, tr, sc, tab=T: tab[(tab.session_set == s) & (tab.train == tr) & (tab.score == sc)].iloc[0]

# ------------------------------------------------------------------ table A1
rows = []
for tr, sc in CELL:
    for s in (SETS if (tr, sc) != ("all", "all") else SETS[:1]):
        r = g(s, tr, sc)
        rows.append({"train / score": CELL[(tr, sc)], "set": "none" if (tr, sc) == ("all", "all") else NAME[s], "sessions scored": int(r.n_sessions),
                     "sound F1 (mean of 10)": f3(r.sound_pooled_f1_mean), "fusion F1 (mean of 10)": f3(r.fusion_pooled_f1_mean),
                     "fusion − sound, pp: mean (SD) [min, max]": f"{r.pooled_d_f1_pp_mean:.2f} ({r.pooled_d_f1_pp_sd:.2f}) [{r.pooled_d_f1_pp_min:.2f}, {r.pooled_d_f1_pp_max:.2f}]",
                     "partitions > 0": f"{int(r.partitions_positive)}/10", "partitions whose bootstrap CI excludes 0": f"{int(r.partitions_boot_ci_excludes_zero)}/10",
                     "corrected resampled mean [95% CI], pp": f"{r.nb_d_f1_pp:.2f} [{r.nb_ci_lo_pp:.2f}, {r.nb_ci_hi_pp:.2f}]", "p": f2(r.nb_p)})
A1 = md(pd.DataFrame(rows))
# ------------------------------------------------------------------ table A2 (per partition)
parts = ["p0cpu"] + [f"p{i}" for i in range(10)]; rows = []
for tr, sc in [("all", "without"), ("without", "without")]:
    for s in SETS:
        x = C[(C.session_set == s) & (C.train == tr) & (C.score == sc)].set_index("partition")
        r = {"train / score": CELL[(tr, sc)], "set": NAME[s]}
        for p in parts:
            v = x.loc[p]; star = "*" if (v.boot_d_f1_lo_pp > 0 or v.boot_d_f1_hi_pp < 0) else ""
            r["p0 (CPU, shipped)" if p == "p0cpu" else p] = f"{v.pooled_d_f1_pp:.2f}{star}"
        rows.append(r)
A2 = md(pd.DataFrame(rows))
# ------------------------------------------------------------------ table A3 (effect of retraining)
ET = E[E.manifest == "ten_gpu"]; rows = []
for _, r in ET.iterrows():
    rows.append({"set": NAME[r.session_set], "change in (fusion − sound), pp: mean (SD) [min, max]": f"{r.change_in_gain_pp_mean:.2f} ({r.change_in_gain_pp_sd:.2f}) [{r.change_in_gain_pp_min:.2f}, {r.change_in_gain_pp_max:.2f}]",
                 "partitions with larger gain after retraining": f"{int(r.partitions_positive)}/10", "corrected resampled mean [95% CI], pp": f"{r.nb_change_pp:.2f} [{r.nb_ci_lo_pp:.2f}, {r.nb_ci_hi_pp:.2f}]",
                 "sound F1 change, pp: mean [min, max]": f"{r.sound_f1_change_pp_mean:.2f} [{r.sound_f1_change_pp_min:.2f}, {r.sound_f1_change_pp_max:.2f}]",
                 "fusion F1 change, pp: mean [min, max]": f"{r.fusion_f1_change_pp_mean:.2f} [{r.fusion_f1_change_pp_min:.2f}, {r.fusion_f1_change_pp_max:.2f}]"})
A3 = md(pd.DataFrame(rows))
# ------------------------------------------------------------------ table C1 (controls, primary partition)
rows = []
for s in SETS:
    k = K[(K.session_set == s) & (K.statistic == "fusion_minus_sound_pooled_f1_pp")].iloc[0]
    ks = K[(K.session_set == s) & (K.statistic == "sound_pooled_f1")].iloc[0]; kf = K[(K.session_set == s) & (K.statistic == "fusion_pooled_f1")].iloc[0]
    rows.append({"set": NAME[s], "score-only (GPU), pp": f2(k.score_only_gpu), "questionable removed (GPU), pp": f2(k.questionable_removed_gpu),
                 "questionable removed (CPU, shipped), pp": f2(k.questionable_removed_cpu_shipped),
                 "20 random draws, pp: mean (SD) [min, median, max]": f"{k.draws_mean:.2f} ({k.draws_sd:.2f}) [{k.draws_min:.2f}, {k.draws_median:.2f}, {k.draws_max:.2f}]",
                 "draws ≥ questionable (GPU)": f"{int(k.draws_at_or_above_questionable_gpu)}/20", "draws ≥ questionable (CPU, shipped)": f"{int(k.draws_at_or_above_questionable_cpu_shipped)}/20",
                 "sound F1: questionable / draws mean [min, max]": f"{ks.questionable_removed_gpu:.3f} / {ks.draws_mean:.3f} [{ks.draws_min:.3f}, {ks.draws_max:.3f}]",
                 "fusion F1: questionable / draws mean [min, max]": f"{kf.questionable_removed_gpu:.3f} / {kf.draws_mean:.3f} [{kf.draws_min:.3f}, {kf.draws_max:.3f}]"})
C1 = md(pd.DataFrame(rows))
# ------------------------------------------------------------------ tables B1-B3 (leave-one-batch-out)
P = LS[LS.batch == "pooled"]; rows = []
sc_ = lambda s, tr, sc, arm: P[(P.session_set == s) & (P.train == tr) & (P.score == sc) & (P.arm == arm)].macro_f1_RO.iloc[0]
con = lambda s, tr, sc, c, ref="gpu_refit": LC[(LC.session_set == s) & (LC.train == tr) & (LC.score == sc) & (LC.contrast == c) & (LC.reference_knock_cnn == ref)].iloc[0]
def brow(lab, s, tr, sc, ref="gpu_refit"):
    a, b = con(s, tr, sc, "R6 - CDR_RO", ref), con(s, tr, sc, "F3 - CDR_RO", ref)
    return {"train / score": lab, "set": "none" if (tr, sc) == ("all", "all") else NAME[s], "knock CNN of CDR-RO": "CPU (shipped, registered)" if ref == "cpu_shipped" else "GPU refit",
            "n": int(a.n_sessions), "CDR-RO": f3(sc_(s, tr, sc, "CDR_RO_cpu_shipped" if ref == "cpu_shipped" else "CDR_RO")), "F3": f3(sc_(s, tr, sc, "F3")), "R6": f3(sc_(s, tr, sc, "R6")),
            "R6 − CDR-RO, pp [95% CI]; p": f"{a.d_f1_pp:.1f} {ci(a.ci_f1_lo_pp, a.ci_f1_hi_pp)}; {pv(a.p_perm)}", "F3 − CDR-RO, pp [95% CI]; p": f"{b.d_f1_pp:.1f} {ci(b.ci_f1_lo_pp, b.ci_f1_hi_pp)}; {pv(b.p_perm)}"}
rows.append(brow(CELL[("all", "all")], SETS[0], "all", "all", "cpu_shipped")); rows.append(brow(CELL[("all", "all")], SETS[0], "all", "all"))
for tr, sc in [("all", "without"), ("without", "without"), ("without", "all")]:
    for s in SETS:
        if tr == "all": rows.append(brow(CELL[(tr, sc)], s, tr, sc, "cpu_shipped"))
        rows.append(brow(CELL[(tr, sc)], s, tr, sc))
B1 = md(pd.DataFrame(rows))
rows = []
for s in SETS:
    for sc in ["all", "without"]:
        for st, lab in [("CDR_RO_macro_f1_RO", "CDR-RO macro-F1"), ("F3_macro_f1_RO", "F3 macro-F1"), ("R6_macro_f1_RO", "R6 macro-F1"), ("R6_minus_CDR_RO_pp", "R6 − CDR-RO, pp"), ("F3_minus_CDR_RO_pp", "F3 − CDR-RO, pp")]:
            k = LK[(LK.session_set == s) & (LK.score == sc) & (LK.statistic == st)].iloc[0]; f = f1 if st.endswith("pp") else f3
            rows.append({"set": NAME[s], "scored": f"{sc} (n = {int(k.n_sessions)})", "statistic": lab, "trained on all": f(k.trained_all), "questionable removed": f(k.questionable_removed),
                         "20 random draws: mean (SD) [min, median, max]": f"{f(k.draws_mean)} ({f(k.draws_sd)}) [{f(k.draws_min)}, {f(k.draws_median)}, {f(k.draws_max)}]",
                         "draws ≥ questionable": f"{int(k.draws_at_or_above_questionable)}/20", "draws ≤ questionable": f"{int(k.draws_at_or_below_questionable)}/20"})
B3 = md(pd.DataFrame(rows))
B2 = md(LP.rename(columns={"session_set": "set"}).assign(set=lambda d: d.set.map(NAME)))

# ------------------------------------------------------------------ seed diagnostic (addition E, 30 November 2026)
SS = pd.read_csv(f"{OUT}/lobo_seed_scores.csv"); SCN = pd.read_csv(f"{OUT}/lobo_seed_contrasts.csv"); SSM = pd.read_csv(f"{OUT}/lobo_seed_summary.csv"); SFL = pd.read_csv(f"{OUT}/lobo_seed_fall.csv")
SCK = json.load(open(f"{OUT}/cnn_seed_check.json")); SEEDS = [42, 1, 2, 3, 4, 5]; SAG = pd.read_csv(f"{OUT}/lobo_seed_agreement.csv")
_gg = SAG[SAG.kind == "gpu_vs_gpu"].predictions_differing_of_104; _cg = SAG[SAG.kind == "cpu_vs_gpu"].set_index("fit_b").predictions_differing_of_104
def seed_row(tr, s, score, lab):
    g = SS[(SS.train == tr) & (SS.session_set == s) & (SS.score == score) & (SS.platform == "gpu") & (SS.batch == "pooled")].set_index("seed")
    m = lambda st: SSM[(SSM.train == tr) & (SSM.session_set == s) & (SSM.score == score) & (SSM.statistic == st) & (SSM.batch == "pooled")].iloc[0]
    a, r6_, f3_ = m("CDR_RO_macro_f1_RO"), m("R6_minus_CDR_RO_pp"), m("F3_minus_CDR_RO_pp")
    r = {"train / score": lab, "set": "none" if s == "none" else NAME[s], "n": int(a.n)}
    for sd in SEEDS: r[f"seed {sd}"] = f3(g.loc[sd, "macro_f1_RO"])
    r["CDR-RO: mean (SD) [min, max]"] = f"{a.seeds_mean:.3f} ({a.seeds_sd:.3f}) [{a.seeds_min:.3f}, {a.seeds_max:.3f}]"
    r["R6 − CDR-RO, pp: mean (SD) [min, max]"] = f"{r6_.seeds_mean:.1f} ({r6_.seeds_sd:.1f}) [{r6_.seeds_min:.1f}, {r6_.seeds_max:.1f}]"
    r["seeds with R6 − CDR-RO CI above 0"] = f"{int(r6_.seeds_ci_lower_above_zero)}/6"
    r["F3 − CDR-RO, pp: mean (SD) [min, max]"] = f"{f3_.seeds_mean:.1f} ({f3_.seeds_sd:.1f}) [{f3_.seeds_min:.1f}, {f3_.seeds_max:.1f}]"
    r["seeds with F3 − CDR-RO CI above 0"] = f"{int(f3_.seeds_ci_lower_above_zero)}/6"
    return r
rows = [seed_row("all", "none", "all", CELL[("all", "all")])]
for s in SETS: rows.append(seed_row("all", s, "without", CELL[("all", "without")]))
for s in SETS: rows.append(seed_row("without", s, "all", CELL[("without", "all")]))
for s in SETS: rows.append(seed_row("without", s, "without", CELL[("without", "without")]))
D1 = md(pd.DataFrame(rows))
rows = []
g0 = SS[(SS.train == "all") & (SS.session_set == "none")]; c0 = SCN[(SCN.train == "all") & (SCN.session_set == "none")]
for plat, sd, lab in [("cpu_shipped", 42, "CPU, seed 42 (registered)")] + [("gpu", k, f"GPU, seed {k}" + (" (as in sections 3–5)" if k == 42 else "")) for k in SEEDS]:
    x = g0[(g0.platform == plat) & (g0.seed == sd)].set_index("batch"); r = {"knock CNN": lab}
    for b in ["Immature", "Mature", "Overmature", "pooled"]: r[f"CDR-RO {b}" + (f" (n = {int(x.loc[b, 'n'])})")] = f3(x.loc[b, "macro_f1_RO"])
    for cnd in ["R6", "F3"]:
        k = c0[(c0.platform == plat) & (c0.seed == sd) & (c0.contrast == f"{cnd} - CDR_RO")].iloc[0]
        r[f"{cnd} − CDR-RO, pp [95% CI]; p"] = f"{k.d_f1_pp:.1f} {ci(k.ci_f1_lo_pp, k.ci_f1_hi_pp)}; {pv(k.p_perm)}"
    rows.append(r)
D2 = md(pd.DataFrame(rows))
rows = []
for _, r in SFL.iterrows():
    rows.append({"set removed from training": NAME[r.session_set], "scored": f"{r.score} (n = {int(r.n)})", "fall at seed 42, pp": f1(r.fall_pp_seed42),
                 "fall over 6 seeds, pp: mean (SD) [min, max]": f"{r.fall_pp_mean:.1f} ({r.fall_pp_sd:.1f}) [{r.fall_pp_min:.1f}, {r.fall_pp_max:.1f}]", "seeds with a fall": f"{int(r.seeds_with_fall)}/6",
                 "CDR-RO trained on all: mean [min, max]": f"{r.trained_all_mean:.3f} [{r.trained_all_min:.3f}, {r.trained_all_max:.3f}]",
                 "CDR-RO trained without: mean [min, max]": f"{r.trained_without_mean:.3f} [{r.trained_without_min:.3f}, {r.trained_without_max:.3f}]",
                 "retrained seeds below the lowest trained-on-all seed": f"{int(r.trained_without_seeds_below_trained_all_min)}/6", "ranges disjoint": "yes" if r.ranges_disjoint else "no"})
D3 = md(pd.DataFrame(rows))
pm = SSM[(SSM.train == "all") & (SSM.session_set == "none") & (SSM.statistic == "CDR_RO_macro_f1_RO") & (SSM.batch == "pooled")].iloc[0]
pr6 = SSM[(SSM.train == "all") & (SSM.session_set == "none") & (SSM.statistic == "R6_minus_CDR_RO_pp")].iloc[0]; pf3 = SSM[(SSM.train == "all") & (SSM.session_set == "none") & (SSM.statistic == "F3_minus_CDR_RO_pp")].iloc[0]
cpu_v = g0[(g0.platform == "cpu_shipped") & (g0.batch == "pooled")].macro_f1_RO.iloc[0]; gpu42 = pm.seed42
pos = lambda v: ("inside" if pm.seeds_min - 1e-12 <= v <= pm.seeds_max + 1e-12 else ("below" if v < pm.seeds_min else "above")) + f" the range of the six GPU seeds ({(v - pm.seeds_mean) / pm.seeds_sd:+.1f} SD from their mean)"
gs_all = g0[(g0.platform == "gpu") & (g0.batch == "pooled")].macro_f1_RO.values
rank42 = int((gs_all > gpu42 + 1e-12).sum()) + 1
bsd = {b: SSM[(SSM.train == "all") & (SSM.session_set == "none") & (SSM.statistic == "CDR_RO_macro_f1_RO") & (SSM.batch == b)].iloc[0] for b in ["Immature", "Mature", "Overmature"]}
def fall_sentence(s):
    a = SFL[(SFL.session_set == s) & (SFL.score == "all")].iloc[0]; w = SFL[(SFL.session_set == s) & (SFL.score == "without")].iloc[0]
    falls = SS[(SS.platform == "gpu") & (SS.batch == "pooled") & (SS.train == "all") & (SS.session_set == "none")].set_index("seed").macro_f1_RO - \
        SS[(SS.platform == "gpu") & (SS.batch == "pooled") & (SS.train == "without") & (SS.session_set == s) & (SS.score == "all")].set_index("seed").macro_f1_RO
    r42 = int((falls > falls[42] + 1e-12).sum()) + 1
    yes = a.seeds_with_fall == 6 and w.seeds_with_fall == 6 and a.fall_mean_over_trained_all_sd >= 2 and w.fall_mean_over_trained_all_sd >= 2
    if yes: verdict = (f"**Yes, in direction and on average**: every seed shows a fall and the mean fall is {a.fall_mean_over_trained_all_sd:.1f} times the seed SD of the unchanged network, "
                       f"{int(a.trained_without_seeds_below_trained_all_min)}/6 retrained seeds lying below the lowest unchanged seed; "
                       + ("the seed ranges do not overlap. " if a.ranges_disjoint else "the seed ranges still overlap. ")
                       + f"The size at seed 42 ({a.fall_pp_seed42:.1f} pp) is the {['largest', 'second largest', 'third largest', 'fourth largest', 'fifth largest', 'smallest'][r42 - 1]} of the six and {a.fall_pp_seed42 / a.fall_pp_mean:.1f} times the six-seed mean")
    else: verdict = (f"**No**: the mean fall is {a.fall_mean_over_trained_all_sd:.1f} times the seed SD of the unchanged network, the fall is absent at {6 - int(a.seeds_with_fall)} of 6 seeds, the seed ranges overlap "
                     f"({int(a.trained_without_seeds_below_trained_all_min)}/6 retrained seeds below the lowest unchanged seed), and the seed-42 fall ({a.fall_pp_seed42:.1f} pp) is the "
                     f"{['largest', 'second largest', 'third largest', 'fourth largest', 'fifth largest', 'smallest'][r42 - 1]} of the six ({a.fall_pp_seed42 / a.fall_pp_mean:.1f} times the six-seed mean)")
    return (f"  - {NAME[s]}: fall {a.fall_pp_seed42:.1f} pp at seed 42; over the six seeds {a.fall_pp_mean:.1f} pp on average (SD {a.fall_pp_sd:.1f}; range {a.fall_pp_min:.1f} to {a.fall_pp_max:.1f}; "
            f"{int(a.seeds_with_fall)}/6 seeds show a fall); retrained CDR-RO {a.trained_without_mean:.3f} [{a.trained_without_min:.3f}, {a.trained_without_max:.3f}] against {a.trained_all_mean:.3f} [{a.trained_all_min:.3f}, {a.trained_all_max:.3f}] "
            f"with the unchanged training set (scored without the set: {w.fall_pp_mean:.1f} pp on average, range {w.fall_pp_min:.1f} to {w.fall_pp_max:.1f}, {int(w.seeds_with_fall)}/6 seeds). Does the fall exceed the seed-to-seed spread? {verdict}.")
FALLTXT = "\n".join(fall_sentence(s) for s in SETS)
rrs = [SSM[(SSM.train == "without") & (SSM.session_set == s) & (SSM.score == "without") & (SSM.statistic == "R6_minus_CDR_RO_pp")].iloc[0] for s in SETS]

# ------------------------------------------------------------------ assertions behind the prose
retr = [g(s, "without", "without") for s in SETS]; so = [g(s, "all", "without") for s in SETS]; prim = g(SETS[0], "all", "all")
assert rule["sets_with_corrected_interval_excluding_zero_retrained_ten_gpu"] == 0 and rule["same_rule_with_p0cpu_manifest"] == 0 and not rule["retrained_gain_consistent_across_partitions"]
assert all(r.nb_ci_lo_pp < 0 < r.nb_ci_hi_pp for r in retr + so + [prim]) and all(r.nb_ci_lo_pp < 0 < r.nb_ci_hi_pp for _, r in T.iterrows())
assert all(r.nb_ci_lo_pp < 0 < r.nb_ci_hi_pp for _, r in ET.iterrows())
p0g = {s: C[(C.partition == "p0") & (C.session_set == s) & (C.train == "without") & (C.score == "without")].pooled_d_f1_pp.iloc[0] for s in SETS}
p0c = {s: C[(C.partition == "p0cpu") & (C.session_set == s) & (C.train == "without") & (C.score == "without")].pooled_d_f1_pp.iloc[0] for s in SETS}
rank = {s: int((C[(C.partition.isin(parts[1:])) & (C.session_set == s) & (C.train == "without") & (C.score == "without")].pooled_d_f1_pp > p0g[s] + 1e-12).sum()) + 1 for s in SETS}
kq = {s: K[(K.session_set == s) & (K.statistic == "fusion_minus_sound_pooled_f1_pp")].iloc[0] for s in SETS}
ksnd = {s: K[(K.session_set == s) & (K.statistic == "sound_pooled_f1")].iloc[0] for s in SETS}; kfus = {s: K[(K.session_set == s) & (K.statistic == "fusion_pooled_f1")].iloc[0] for s in SETS}
Q = pd.read_csv("results/v20/question_sets.csv"); _A = pd.read_csv("results/v21/anchor_sessions.csv"); _anc = set(_A.session_id[_A.anchor.astype(bool)])
n_eval = [int((Q.in_evaluation_268 & Q[f"q_{s}"]).sum()) for s in SETS]; n_anc = [int(Q.session_id[Q[f"q_{s}"]].isin(_anc).sum()) for s in SETS]
n_ep = [int(LP[(LP.session_set == s) & (LP.batch == "pooled")].in_set.iloc[0]) for s in SETS]
lk = lambda s, sc, st: LK[(LK.session_set == s) & (LK.score == sc) & (LK.statistic == st)].iloc[0]
reg = con(SETS[0], "all", "all", "R6 - CDR_RO", "cpu_shipped"); gpu0 = con(SETS[0], "all", "all", "R6 - CDR_RO"); f3reg = con(SETS[0], "all", "all", "F3 - CDR_RO", "cpu_shipped"); f3gpu = con(SETS[0], "all", "all", "F3 - CDR_RO")
rr = [con(s, "without", "without", "R6 - CDR_RO") for s in SETS]; ff = [con(s, "without", "without", "F3 - CDR_RO") for s in SETS]
assert all(lk(s, "all", "CDR_RO_macro_f1_RO").draws_at_or_below_questionable <= 1 for s in SETS)
assert all(con(s, "all", "without", c, r).ci_f1_lo_pp < 0 for s in SETS for c in ["R6 - CDR_RO", "F3 - CDR_RO"] for r in ["gpu_refit", "cpu_shipped"])
assert all(r.ci_f1_lo_pp > 0 for r in rr) and not reg.meets_registered_criterion and not gpu0.meets_registered_criterion
cdr = {s: sc_(s, "without", "all", "CDR_RO") for s in SETS}; r6 = {s: sc_(s, "without", "all", "R6") for s in SETS}; f3v = {s: sc_(s, "without", "all", "F3") for s in SETS}
cdr0 = sc_(SETS[0], "all", "all", "CDR_RO"); cdrc = sc_(SETS[0], "all", "all", "CDR_RO_cpu_shipped"); r60 = sc_(SETS[0], "all", "all", "R6"); f30 = sc_(SETS[0], "all", "all", "F3")
assert all(cdr[s] < cdr0 for s in SETS) and all(r6[s] < r60 for s in SETS) and all(f3v[s] < f30 for s in SETS)
assert LS[(LS.session_set == "excl_harvest") & LS.arm.isin(["F3", "R6"])].drop(columns="session_set").reset_index(drop=True).equals(
    LS[(LS.session_set == "excl_loginc") & LS.arm.isin(["F3", "R6"])].drop(columns="session_set").reset_index(drop=True))
cls_identity = float(FI.max_abs_diff_vs_shipped.max())

SEEDSEC = f"""## 5b. Seed variability of the batch-held-out knock CNN (addition requested by the lead, 30 November 2026)

**Post hoc addition, requested after the results of sections 3–5 had been seen** (it also bears on Reviewer 1, comment 3: what the CPU/GPU
difference of the knock CNN implies for the reliability of reported differences). The M0 network behind CDR-RO was refitted on the GPU with
seeds 1–5 in addition to the shipped seed 42, on the same data, with the unchanged training set and with each exclusion set removed from
training (60 fits; `CNN_SEED` switch of `cnn_label.py`). With the default seed the script reproduces the earlier fits bit for bit
({SCK['default_seed_fits_compared_with_first_run']} fits refitted with `CNN_SEED` unset: max abs diff = {SCK['default_seed_max_abs_diff']:g}; {SCK['explicit_seed42_fits_compared']} with `CNN_SEED=42`: {SCK['explicit_seed42_max_abs_diff']:g}; `cnn_seed_check.json`).
F3 and R6 are deterministic logistic probes without a seed, so the contrasts vary with the CNN seed only. No other result of this
directory was changed. Six seeds describe the spread only roughly.

Table S1. Primary policy (all sessions in training), 104 endpoint sessions: CDR-RO per seed and batch, and the contrasts per seed with the
registered fruit-cluster bootstrap interval and permutation p.

{D2}

Table S2. CDR-RO (pooled macro-F1 over Ripe/Overripe) per seed, and the contrasts over the six GPU seeds. "CI above 0" = the lower limit of
the fruit-cluster bootstrap 95% interval of that seed is above zero.

{D1}

Table S3. Fall of CDR-RO when a set is removed from training (trained on all minus trained without; same seed, same scored sessions).

{D3}

Reading.
- **Seed-to-seed spread under the primary policy.** Over the six GPU seeds CDR-RO is {pm.seeds_mean:.3f} on average (SD {pm.seeds_sd:.3f}; range {pm.seeds_min:.3f} to {pm.seeds_max:.3f});
  per batch the SD is {bsd['Immature'].seeds_sd:.3f} (Immature), {bsd['Mature'].seeds_sd:.3f} (Mature) and {bsd['Overmature'].seeds_sd:.3f} (Overmature). The registered CPU value {cpu_v:.3f} is {pos(cpu_v)};
  the GPU seed-42 value {gpu42:.3f} is {pos(gpu42)} and ranks {rank42} of 6 (1 = highest). The CPU/GPU difference of {abs(100 * (gpu42 - cpu_v)):.1f} pp at seed 42 is therefore
  {"within" if abs(gpu42 - cpu_v) <= (pm.seeds_max - pm.seeds_min) + 1e-12 else "larger than"} the range that a change of seed alone produces on one platform ({100 * (pm.seeds_max - pm.seeds_min):.1f} pp).
  In gated predictions: the CPU fit and the GPU fit with the same seed 42 differ in {int(_cg['gpu_42'])} of 104 sessions; two GPU fits with different seeds differ in
  {int(_gg.min())} to {int(_gg.max())} sessions (median {_gg.median():.0f} over the 15 pairs; `lobo_seed_agreement.csv`). In the Overmature batch every fit has the same score ({bsd['Overmature'].seeds_mean:.3f}).
- **Contrasts under the primary policy.** R6 − CDR-RO is {pr6.seeds_mean:.1f} pp on average over the seeds (SD {pr6.seeds_sd:.1f}; range {pr6.seeds_min:.1f} to {pr6.seeds_max:.1f}; the interval of a single
  seed lies above zero for {int(pr6.seeds_ci_lower_above_zero)}/6 seeds); F3 − CDR-RO is {pf3.seeds_mean:.1f} pp (SD {pf3.seeds_sd:.1f}; range {pf3.seeds_min:.1f} to {pf3.seeds_max:.1f}; {int(pf3.seeds_ci_lower_above_zero)}/6). The registered
  values ({reg.d_f1_pp:.1f} and {f3reg.d_f1_pp:.1f} pp, CPU reference) are single draws from a distribution of about this width: a difference against CDR-RO of a few points
  cannot be distinguished from the choice of seed or platform of the reference network.
- **Does the fall of CDR-RO exceed the seed-to-seed spread?** (scored on all 104 sessions unless stated; "yes" is written only if every
  seed shows a fall on both scoring populations and the mean fall is at least twice the seed SD of the unchanged network — a criterion
  chosen after the data had been seen, stated so that the verdict can be checked against Table S3)
{FALLTXT}
  In all three cases the seed-42 values of sections 3–5 (0.692 → 0.569 / 0.590 / 0.439) overstate the typical fall: the six-seed means are
  {SFL[(SFL.session_set == 'excl_disputed') & (SFL.score == 'all')].trained_all_mean.iloc[0]:.3f} → {SFL[(SFL.session_set == 'excl_disputed') & (SFL.score == 'all')].trained_without_mean.iloc[0]:.3f} / {SFL[(SFL.session_set == 'excl_loginc') & (SFL.score == 'all')].trained_without_mean.iloc[0]:.3f} / {SFL[(SFL.session_set == 'excl_harvest') & (SFL.score == 'all')].trained_without_mean.iloc[0]:.3f}.
- **Retrained contrasts.** R6 − CDR-RO with both arms trained and scored without the set is {rrs[0].seeds_mean:.1f}, {rrs[1].seeds_mean:.1f} and {rrs[2].seeds_mean:.1f} pp on average over the seeds
  (ranges {rrs[0].seeds_min:.1f} to {rrs[0].seeds_max:.1f}, {rrs[1].seeds_min:.1f} to {rrs[1].seeds_max:.1f}, {rrs[2].seeds_min:.1f} to {rrs[2].seeds_max:.1f}; interval above zero for {int(rrs[0].seeds_ci_lower_above_zero)}/6, {int(rrs[1].seeds_ci_lower_above_zero)}/6 and {int(rrs[2].seeds_ci_lower_above_zero)}/6 seeds),
  against {rr[0].d_f1_pp:.1f}, {rr[1].d_f1_pp:.1f} and {rr[2].d_f1_pp:.1f} pp at seed 42 (Table B1).
"""

assert all(SFL[(SFL.score == "all")].fall_pp_seed42.values > SFL[(SFL.score == "all")].fall_pp_mean.values * 1.3)      # "overstate the typical fall", "largely specific to seed 42"
assert SCK["default_seed_max_abs_diff"] == 0.0 and SCK["explicit_seed42_max_abs_diff"] == 0.0
txt = f"""# RA3 — Label policy across partitions, batch-held-out arms and deletion controls (revision 1; Reviewer 4, comment 4)

Plan: `docs/ANALYSIS_PLAN_revision1.md`, section RA3 (tag `prereg-revision1`). **Post hoc sensitivity analysis** requested by a reviewer; it
does not replace any registered analysis. Code: `src/revision1/label_policy/`. Tables: this directory. Deviations and additions:
`DEVIATIONS.md`. Regenerate and compare: `bash src/revision1/label_policy/run_label_policy.sh` (or `REV1_LABEL=1 ./run_all.sh`).

Exclusion sets (frozen, `results/v20/question_sets.csv`, nested): **disputed** = 12 sessions whose file-name codes disagree;
**+ log-inconsistent** = 19; **+ harvest signs** = 34 (adds 15 Unripe sessions whose fruit showed softening or aroma at harvest).
Of the 268 evaluation sessions {n_eval[0]}, {n_eval[1]} and {n_eval[2]} are in the sets ({268 - n_eval[0]}, {268 - n_eval[1]} and {268 - n_eval[2]} sessions scored without them).
"Fusion" = equal-weight mean of the session probabilities of the thermal SVM-RBF, the knock CNN and the RGB EfficientNet-B0 probe;
"sound" = the knock CNN. Statistic: pooled session macro-F1 of fusion minus sound, in percentage points (pp).

**Train / score cells.** *all / all*: trained on every session, scored on every session (primary label policy). *all / without*:
trained on every session, the set removed from scoring only. *without / without*: the set removed from every training fold **and** from
scoring ("retrained"). *without / all*: the set removed from training, every session scored (the removed sessions are scored against their
common label by models that never saw a session of the set). Fruit folds never change.

## 1. What was run and where

| part | fits | platform |
|---|---|---|
| thermal SVM-RBF, RGB probe: 10 partitions × (none + 3 sets), 5 outer folds; 60 control draws on p0 | 2 × 100 × 5 fits | Mac (macOS arm64), conda env `durian`: Python 3.12.16, scikit-learn 1.9.1, numpy 2.5.4, pandas 3.1.0; CPU, `OMP_NUM_THREADS=4`, `CAND_NJ=2` |
| knock CNN: 10 partitions × (none + 3 sets) × 5 outer folds (200); 20 draws × 3 sets × 5 folds on p0 (300); leave-one-batch-out none + 3 sets (12) and, as an addition, 60 control draws (180) | 692 fits | GPU host: NVIDIA RTX 3090 Ti, env `flyvis-cuda`: torch 2.14.1+cu130 (CUDA 13.0, cuDNN 9.24.0), numpy 2.5.4, pandas 3.0.6; `cudnn.deterministic=True`; three fits at a time, about 20 s each (3.8 GPU-hours summed) |
| F3 (and R6 by the registered anchored shift): leave-one-batch-out, none + 3 sets (12) and, as an addition, 60 control draws (180) | 192 fits | GPU host, **CPU only** (`CUDA_VISIBLE_DEVICES=""`), env `durian-fm`: Python 3.12, scikit-learn {F3I['sklearn']}, numpy {F3I['numpy']}, pandas {F3I['pandas']}; frozen round-5 embeddings `~/durian_r5/emb`; 2 threads |
| evaluation (all tables) | – | Mac, env `durian` |

The shipped primary-partition knock CNN of the paper (and of `results/v20`) was fitted on **CPU**; the shipped fits of the ten partitions
(`intermediate_v14/cnn/`) on the **same GPU host and environment as here**. Following the plan, the ten-partition analysis uses GPU fits for
all ten partitions and reports the shipped CPU fit of p0 beside them. Seeds: every CNN fit uses seed 42 (as shipped); classical models
`random_state=42`; control draws `numpy.default_rng(1000 + draw)`, draw = 1..20; bootstrap 2,000 resamples, seed 42; permutation 20,000, seed 42.

## 2. Reproduction controls (all passed)

| control | result |
|---|---|
| classical refits with no exclusion vs shipped `intermediate_v14/fits/p0..p9` (20 files) | max abs diff = {cls_identity:g} |
| classical refits of p0 (none + 3 sets) vs shipped `results/v20/fits` | max abs diff = {max(v for k, v in ident.items() if k.startswith('classical_p0_vs_v20')):g} |
| `results/v20/results.csv` and `comparisons.csv` (primary partition, CPU knock CNN) recomputed by this pipeline | max abs diff = {ident['v20_results_csv_max_abs_diff']:.1e} and {ident['v20_comparisons_csv_max_abs_diff']:.1e} |
| GPU knock-CNN refits with the unchanged exclusion list vs the shipped GPU fits `intermediate_v14/cnn` ({CI_['n_fits_compared']} fits, knock level) | max abs diff = {CI_['max']:g} (bit-identical) |
| corrected resampled interval of the main text for fusion vs sound (H1 of `results/v19/comparisons_macro_f1.csv`), from the *all / all* cell with p0 = CPU fit | max abs diff = {ident['v19_H1_corrected_interval_max_abs_diff_pp']:g} pp |
| F3 refit with no exclusion vs `results/round6/probe_sessions_with_intake.parquet` (F3, leave-one-batch-out, {F3I['rows_compared']} rows) | max abs diff = {F3I['none_vs_round6_F3_lobo_max_abs_diff']:.1e} |
| registered scores of CDR-RO, F3, R6 and the registered contrast R6 − CDR-RO (`results/round6`) recomputed | max abs diff = {max(LI['registered_CDR_RO_macro_f1_RO_abs_diff'], LI['registered_F3_macro_f1_RO_abs_diff'], LI['registered_R6_macro_f1_RO_abs_diff']):g} and {LI['registered_R6_vs_CDR_RO_contrast_max_abs_diff']:g} |
| knock-CNN inputs on the GPU host: labels and the 106-recording exclusion list rebuilt from the package data | equal (`cnn_verify_inputs.json`); log-mel array verified functionally by the bit-identical refits above |
{"| clean rerun of all 692 knock-CNN fits in a fresh directory (same host) | " + str(RR['knock_arrays_compared']) + " arrays, max abs diff = " + format(RR['knock_max_abs_diff'], 'g') + "; recording probabilities max abs diff = " + format(RR['recording_max_abs_diff'], 'g') + " |" if RR else "| clean rerun of the knock-CNN fits | see DEVIATIONS.md |"}
| clean rerun of the F3 refits (none + 3 sets) | output file byte-identical |
| clean rerun of the 200 classical refit files and of every table (`LP_REFIT=1 run_label_policy.sh`, fresh directory) | max abs diff = 0; all tables identical (`logs/run_label_policy_refit.log.txt`) |

**Platform difference of the knock CNN (stated as required).** Primary partition, retrained cell, fusion − sound: GPU refit
{p0g['excl_disputed']:.2f} / {p0g['excl_loginc']:.2f} / {p0g['excl_harvest']:.2f} pp; shipped CPU fit {p0c['excl_disputed']:.2f} / {p0c['excl_loginc']:.2f} / {p0c['excl_harvest']:.2f} pp
(disputed / + log-inconsistent / + harvest signs). Leave-one-batch-out: the GPU refit of the unchanged M0 network gives CDR-RO = {cdr0:.3f} against the
registered {cdrc:.3f} (CPU); {LI['CDR_RO_gpu_none_vs_cpu_shipped_gated_predictions_changed_of_104']} of the 104 gated endpoint predictions differ (max difference of a session
probability {LI['CDR_RO_gpu_none_vs_cpu_shipped_session_prob_max_abs_diff']:.2f}). The batch-held-out knock CNN is therefore not numerically stable across platforms, and every retrained
contrast of section 5 is given against the GPU refit (same platform) with the registered CPU reference beside it where it exists.

## 3. (a) Ten partitions × three sets × four train/score cells

Table A1. Fusion − sound, pooled session macro-F1, ten partitions p0–p9 (knock CNN on GPU for all ten). "Corrected resampled" = the
interval of the main text (Nadeau–Bengio corrected t on the 10 × 5 fold differences in macro-F1, n_test/n_train = 0.25). Bootstrap CI of
one partition = fruit-cluster bootstrap, conditional on the fitted predictions.

{A1}

Table A2. Fusion − sound per partition (pp). `*` = the fruit-cluster bootstrap 95% CI of that partition excludes zero.

{A2}

Table A3. Effect of retraining on the same scored sessions: (fusion − sound) retrained minus (fusion − sound) score-only, ten GPU partitions.

{A3}

Reading. Under the primary policy the mean-rule fusion exceeds sound by {prim.pooled_d_f1_pp_mean:.2f} pp on average over the ten partitions
(range {prim.pooled_d_f1_pp_min:.2f} to {prim.pooled_d_f1_pp_max:.2f}; {int(prim.partitions_positive)}/10 positive; corrected interval [{prim.nb_ci_lo_pp:.2f}, {prim.nb_ci_hi_pp:.2f}]).
After retraining without the questionable sessions the mean gain is {retr[0].pooled_d_f1_pp_mean:.2f}, {retr[1].pooled_d_f1_pp_mean:.2f} and {retr[2].pooled_d_f1_pp_mean:.2f} pp
for the three sets ({int(retr[0].partitions_positive)}/10, {int(retr[1].partitions_positive)}/10 and {int(retr[2].partitions_positive)}/10 partitions positive), with corrected intervals
[{retr[0].nb_ci_lo_pp:.2f}, {retr[0].nb_ci_hi_pp:.2f}], [{retr[1].nb_ci_lo_pp:.2f}, {retr[1].nb_ci_hi_pp:.2f}] and [{retr[2].nb_ci_lo_pp:.2f}, {retr[2].nb_ci_hi_pp:.2f}] — **every corrected interval
of every cell includes zero**. The 4–5 pp gain of the one-partition analysis (Supplementary Text D.2) is the primary partition's value
({p0g['excl_disputed']:.2f} / {p0g['excl_loginc']:.2f} / {p0g['excl_harvest']:.2f} pp on GPU; rank {rank['excl_disputed']}, {rank['excl_loginc']} and {rank['excl_harvest']} of the ten partitions, 1 = largest), not the typical one:
across partitions retraining changes the gain by {ET.iloc[0].change_in_gain_pp_mean:+.2f}, {ET.iloc[1].change_in_gain_pp_mean:+.2f} and {ET.iloc[2].change_in_gain_pp_mean:+.2f} pp on average,
with {int(ET.iloc[0].partitions_positive)}, {int(ET.iloc[1].partitions_positive)} and {int(ET.iloc[2].partitions_positive)} of ten partitions showing an increase (Table A3). In the retrained cell the bootstrap interval of a single
partition excludes zero in {int(retr[0].partitions_boot_ci_excludes_zero)}, {int(retr[1].partitions_boot_ci_excludes_zero)} and {int(retr[2].partitions_boot_ci_excludes_zero)} of ten partitions. The summary with the CPU fit of p0 in place of the GPU fit
(`across_partitions.csv`, manifest `p0cpu_p1to9_gpu`) leads to the same statements.

## 4. (c) Deletion variability: 20 matched random-removal draws per set (primary partition)

Each draw removes from training the same number of sessions as the set, chosen at random among the sessions **not** in the set, matched on
harvest batch × common label (the questionable sessions stay in training); scoring is on the same sessions as the retrained cell. All three
models are refitted for every draw (knock CNN on GPU). No p-value is claimed.

Table C1. Fusion − sound on the primary partition (pp) and its components.

{C1}

The three shipped draws of the strictest set (CPU knock CNN, seeds 1–3; kept as reported, not counted among the 20): {", ".join(f"{v:.2f}" for v in K3[K3.training.str.startswith('ctrl')].fusion_minus_sound_pooled_f1_pp)} pp.

Reading. On the primary partition the gain after removing the questionable sessions ({kq['excl_disputed'].questionable_removed_gpu:.2f}, {kq['excl_loginc'].questionable_removed_gpu:.2f}, {kq['excl_harvest'].questionable_removed_gpu:.2f} pp)
is reached or exceeded by {int(kq['excl_disputed'].draws_at_or_above_questionable_gpu)}, {int(kq['excl_loginc'].draws_at_or_above_questionable_gpu)} and {int(kq['excl_harvest'].draws_at_or_above_questionable_gpu)} of the 20 random draws; removing as many random sessions gives
{kq['excl_disputed'].draws_mean:.2f}, {kq['excl_loginc'].draws_mean:.2f} and {kq['excl_harvest'].draws_mean:.2f} pp on average (SD {kq['excl_disputed'].draws_sd:.2f}, {kq['excl_loginc'].draws_sd:.2f}, {kq['excl_harvest'].draws_sd:.2f}). For the two stricter sets the
primary-partition gain is thus outside the range produced by deleting the same amount of data at random; for the disputed set it is inside
it. Deletion alone moves the difference by about ±{max(kq[s].draws_sd for s in SETS):.1f} pp (SD) and by up to {max(kq[s].draws_max - kq[s].draws_min for s in SETS):.1f} pp between draws. The components show that
sound alone is lower after questionable-set removal than after most random removals (its macro-F1 is reached or exceeded by
{int(ksnd['excl_disputed'].draws_at_or_above_questionable_gpu)}, {int(ksnd['excl_loginc'].draws_at_or_above_questionable_gpu)} and {int(ksnd['excl_harvest'].draws_at_or_above_questionable_gpu)} of 20 draws), while the fusion macro-F1 is reached or exceeded by {int(kfus['excl_disputed'].draws_at_or_above_questionable_gpu)}, {int(kfus['excl_loginc'].draws_at_or_above_questionable_gpu)} and {int(kfus['excl_harvest'].draws_at_or_above_questionable_gpu)} of 20 draws;
the larger difference on this partition therefore reflects a weaker retrained knock CNN as well as a stronger fusion. This control exists for the primary partition only; section 3 shows that the size of the gain on that partition
is not reproduced on the other nine.

## 5. (b) Batch-held-out analyses: CDR-RO, F3, R6 refitted without each set

Population: the 104 round-4 endpoint sessions (Ripe/Overripe), registered anchor rule (W0; the intake sessions used by the R6 shift are
unchanged). Endpoint sessions in the sets: {n_ep[0]} (disputed), {n_ep[1]} (+ log-inconsistent), {n_ep[2]} (+ harvest signs) — the 15 sessions added by the third
set carry the label Unripe and none is an endpoint session, so for F3 and R6 the third set removes the same training rows and the same scored sessions as the second
(identical F3/R6 results); it differs for CDR-RO, whose three-class knock CNN also loses those Unripe recordings.

Table B0. Endpoint sessions by set.

{B2}

Table B1. Pooled macro-F1 over Ripe/Overripe and paired contrasts (fruit-cluster bootstrap 95% CI, 2,000 resamples; fruit-level permutation p).
In the retrained cells all three arms are trained without the set.

{B1}

Table B2 (**addition to the plan**, see DEVIATIONS.md). The 20 matched random-removal draws of each set applied to the batch-held-out arms
(all three arms refitted without the random sessions; questionable sessions stay in training).

{B3}

Reading. (i) With the unchanged training set the contrast is R6 − CDR-RO = {reg.d_f1_pp:.1f} pp {ci(reg.ci_f1_lo_pp, reg.ci_f1_hi_pp)} against the registered CPU reference
and {gpu0.d_f1_pp:.1f} pp {ci(gpu0.ci_f1_lo_pp, gpu0.ci_f1_hi_pp)} against the GPU refit of the same network; F3 − CDR-RO = {f3reg.d_f1_pp:.1f} {ci(f3reg.ci_f1_lo_pp, f3reg.ci_f1_hi_pp)} and {f3gpu.d_f1_pp:.1f} {ci(f3gpu.ci_f1_lo_pp, f3gpu.ci_f1_hi_pp)}.
Removing the sets from **scoring only** changes these contrasts by at most {max(abs(con(s, 'all', 'without', c, r).d_f1_pp - con(s, 'all', 'all', c, r).d_f1_pp) for s in SETS for c in ['R6 - CDR_RO', 'F3 - CDR_RO'] for r in ['gpu_refit', 'cpu_shipped']):.1f} pp and no interval excludes zero.
(ii) Removing the sets from **training** lowers every arm, but very unequally (scored on all 104 sessions): R6 {r60:.3f} → {r6['excl_disputed']:.3f} / {r6['excl_loginc']:.3f} / {r6['excl_harvest']:.3f};
F3 {f30:.3f} → {f3v['excl_disputed']:.3f} / {f3v['excl_loginc']:.3f} / {f3v['excl_harvest']:.3f}; CDR-RO {cdr0:.3f} → {cdr['excl_disputed']:.3f} / {cdr['excl_loginc']:.3f} / {cdr['excl_harvest']:.3f}. The retrained contrasts
R6 − CDR-RO = {rr[0].d_f1_pp:.1f} {ci(rr[0].ci_f1_lo_pp, rr[0].ci_f1_hi_pp)}, {rr[1].d_f1_pp:.1f} {ci(rr[1].ci_f1_lo_pp, rr[1].ci_f1_hi_pp)} and {rr[2].d_f1_pp:.1f} {ci(rr[2].ci_f1_lo_pp, rr[2].ci_f1_hi_pp)} pp (trained without / scored without)
are therefore larger and their intervals exclude zero, **because the knock-CNN reference deteriorates, not because the anchored fusion improves**
(R6 itself is {abs(100 * (min(r6.values()) - r60)):.1f} pp lower at most). F3 − CDR-RO becomes {ff[0].d_f1_pp:.1f} {ci(ff[0].ci_f1_lo_pp, ff[0].ci_f1_hi_pp)}, {ff[1].d_f1_pp:.1f} {ci(ff[1].ci_f1_lo_pp, ff[1].ci_f1_hi_pp)} and {ff[2].d_f1_pp:.1f} {ci(ff[2].ci_f1_lo_pp, ff[2].ci_f1_hi_pp)} pp.
(iii) The reference is unstable under any refit: random removal of the same number of matched sessions moves CDR-RO over a range of
{min(lk(s, 'all', 'CDR_RO_macro_f1_RO').draws_min for s in SETS):.3f}–{max(lk(s, 'all', 'CDR_RO_macro_f1_RO').draws_max for s in SETS):.3f} (SD about {np.mean([lk(s, 'all', 'CDR_RO_macro_f1_RO').draws_sd for s in SETS]):.2f}), R6 over {min(lk(s, 'all', 'R6_macro_f1_RO').draws_min for s in SETS):.3f}–{max(lk(s, 'all', 'R6_macro_f1_RO').draws_max for s in SETS):.3f} (SD about {np.mean([lk(s, 'all', 'R6_macro_f1_RO').draws_sd for s in SETS]):.2f}),
and R6 − CDR-RO from {min(lk(s, 'all', 'R6_minus_CDR_RO_pp').draws_min for s in SETS):.1f} to {max(lk(s, 'all', 'R6_minus_CDR_RO_pp').draws_max for s in SETS):.1f} pp (mean {np.mean([lk(s, 'all', 'R6_minus_CDR_RO_pp').draws_mean for s in SETS]):.1f} pp). Against that reference distribution the questionable-set
CDR-RO is at or below {int(lk('excl_disputed', 'all', 'CDR_RO_macro_f1_RO').draws_at_or_below_questionable)}, {int(lk('excl_loginc', 'all', 'CDR_RO_macro_f1_RO').draws_at_or_below_questionable)} and {int(lk('excl_harvest', 'all', 'CDR_RO_macro_f1_RO').draws_at_or_below_questionable)} of 20 draws, and the questionable-set R6 − CDR-RO is reached or exceeded by
{int(lk('excl_disputed', 'all', 'R6_minus_CDR_RO_pp').draws_at_or_above_questionable)}, {int(lk('excl_loginc', 'all', 'R6_minus_CDR_RO_pp').draws_at_or_above_questionable)} and {int(lk('excl_harvest', 'all', 'R6_minus_CDR_RO_pp').draws_at_or_above_questionable)} of 20 draws (scored on all; {int(lk('excl_disputed', 'without', 'R6_minus_CDR_RO_pp').draws_at_or_above_questionable)}, {int(lk('excl_loginc', 'without', 'R6_minus_CDR_RO_pp').draws_at_or_above_questionable)}, {int(lk('excl_harvest', 'without', 'R6_minus_CDR_RO_pp').draws_at_or_above_questionable)} scored without). Removing the questionable
sessions thus lowers the batch-held-out knock CNN at least as much as 19 or 20 of 20 matched random removals do; this analysis cannot say why,
and these are single fits with seed 42. Section 5b, added later, shows that the size of this fall is largely specific to seed 42.

{SEEDSEC}
## 6. Wording rule (plan, RA3), applied literally

- The abstract states the fusion result "under the primary label policy". (Unconditional in the plan.)
- "The retrained gain is called 'consistent across partitions' only if the corrected interval across the ten partitions excludes zero for at
  least two of the three sets": the corrected interval of the retrained cell excludes zero for **{rule['sets_with_corrected_interval_excluding_zero_retrained_ten_gpu']} of 3 sets** (ten GPU partitions; also {rule['same_rule_with_p0cpu_manifest']} of 3 with
  the CPU fit of p0). **The condition is not met: the retrained gain is to be described as dependent on the partition as well as on the label policy.**
  Suggested sentence: "Across the ten partitions, retraining without the questionable sessions gave a mean fusion-over-sound difference of
  {retr[0].pooled_d_f1_pp_mean:.1f}, {retr[1].pooled_d_f1_pp_mean:.1f} and {retr[2].pooled_d_f1_pp_mean:.1f} pp for the three exclusion sets (corrected resampled 95% intervals [{retr[0].nb_ci_lo_pp:.1f}, {retr[0].nb_ci_hi_pp:.1f}], [{retr[1].nb_ci_lo_pp:.1f}, {retr[1].nb_ci_hi_pp:.1f}]
  and [{retr[2].nb_ci_lo_pp:.1f}, {retr[2].nb_ci_hi_pp:.1f}], all including zero); the 4–5 pp gain of the primary partition was among the largest of the ten and depends
  on the partition as well as on the label policy."

## 7. Limitations

1. Post hoc and reviewer-requested; nothing here was registered before the data had been seen, and section 5 Table B2, Table A3 and
   section 5b were added after the planned results had been seen (DEVIATIONS.md).
2. One fit per configuration with one fixed seed (42) in sections 3–5. The control draws measure the effect of deleting data, not
   seed-to-seed variation. Seed variation was quantified afterwards for the batch-held-out knock CNN only (section 5b, six seeds); it is
   not quantified for the ten-partition analysis, the control draws or any other model.
3. The knock CNN was refitted on GPU; the paper's primary-partition CNN is a CPU fit. For p0 the two platforms agree within {max(abs(p0g[s] - p0c[s]) for s in SETS):.2f} pp on the
   retrained gain; no CPU refit exists for partitions 1–9, the control draws or the batch-held-out retrained cells.
4. The corrected resampled interval is an approximation (it does not remove the dependence between overlapping training sets); the bootstrap
   intervals of single partitions and of the batch-held-out contrasts are conditional on the fitted predictions and ignore fitting variability.
   With 104 (89–95 after exclusion) endpoint sessions and three batches, the batch-held-out intervals are wide.
5. Scoring the removed sessions (cells "… / all") uses their common label, which is exactly what is in doubt for them.
6. Control draws are matched on harvest batch × common label only; they are drawn among all sessions not in the set being matched (so a draw
   for a smaller set can contain sessions of a stricter set). Controls for the ten-partition analysis were not run (plan: primary partition).
7. For F3/R6 the third set is indistinguishable from the second (see section 5). The R6 shift keeps using all registered intake sessions,
   {n_anc[2]} of which belong to the third set ({n_anc[1]} to the second, {n_anc[0]} to the first); an anchor-set sensitivity belongs to RA1, not to this analysis.
8. The label sets themselves are the v2.2 definitions; no new label information was obtained (the depositors were not queried).
"""
open(f"{OUT}/RESULTS_SUMMARY.md", "w").write(txt); print("written", f"{OUT}/RESULTS_SUMMARY.md", len(txt), "chars")
