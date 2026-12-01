"""Revision 1b, B7(a): every ten-partition summary with the all-GPU manifest (partition 0 = GPU refit of the knock CNN,
intermediate_v14/cnn, the same host and settings as partitions 1-9) beside the registered mixed manifest (partition 0 = CPU knock
CNN). The registered values stay primary because they are the registered analysis, not because one platform is more accurate.
Sources (ten-partition summaries of the package):
  v19   results/v19 (registered) vs results/v19/p0_gpu_check (DURIAN_P0_PLATFORM=gpu, primary_metric.py): every estimate of
        Tables 3 / S20-S21 (ten-partition fold-mean / pooled macro-F1, accuracy, range) and every comparison of Table 4 / S22
        (corrected resampled interval, p, Holm, partitions favouring the candidate)
  v14   results/v14/partition_per_fold.csv recomputed with both manifests (partition_sensitivity.csv, the corrected resampled
        columns of comparisons_v14.csv); the registered recomputation is asserted equal to the shipped files
  ranking  results/v19/single_sensor_fold_ranking_summary.csv recomputed with both manifests (registered asserted equal)
  label policy  results/revision1/label_policy/across_partitions.csv (shipped with both manifests: p0cpu_p1to9_gpu, ten_gpu)
  B6b   results/revision1b/b6_captures vs results/revision1b/b7_hardware/capture_count_all_gpu (capture_count.py with
        DURIAN_P0_PLATFORM=gpu)
  (v17 matched_space_summary ten-partition accuracy = the v19 ten_foldmean_acc rows; B5 pipeline rows = v19 fixed_* / nestedfam_*.)
usage (repo root): python src/revision1b/b7_hardware/all_gpu_manifest.py OUTDIR -> OUTDIR/all_gpu_values.csv, OUTDIR/all_gpu_intervals.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common_b57 as common  # noqa: E402

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); R = os.path.join(common.ROOT, "results"); RB = os.environ.get("REV1B_DIR", os.path.join(R, "revision1b"))   # B6b input (regenerated copy in run_all)
REG = ["p0cpu"] + [f"p{i}" for i in range(1, 10)]; GPU = [f"p{i}" for i in range(10)]
V, I = [], []
rule = common.interval_rule


def vrow(src, item, q, a, b, count=False):
    """proportions / F1: diff in percentage points; counts (count=True): diff in counts"""
    V.append(dict(source=src, item=item, quantity=q, registered=a, all_gpu=b, diff=(b - a) if count else 100 * (b - a), diff_unit="count" if count else "pp"))


def irow(src, item, q, a, b):   # a, b = (d, lo, hi[, p]) in pp
    I.append(dict(source=src, item=item, quantity=q, registered_d_pp=a[0], registered_lo_pp=a[1], registered_hi_pp=a[2],
                  all_gpu_d_pp=b[0], all_gpu_lo_pp=b[1], all_gpu_hi_pp=b[2], registered_p=a[3] if len(a) > 3 else np.nan,
                  all_gpu_p=b[3] if len(b) > 3 else np.nan, rule_registered=rule(a[1], a[2]), rule_all_gpu=rule(b[1], b[2]),
                  same_rule=rule(a[1], a[2]) == rule(b[1], b[2]), diff_d_pp=b[0] - a[0]))


# ---- v19
ea = pd.read_csv(f"{R}/v19/estimates_summary.csv").set_index("estimate"); eb = pd.read_csv(f"{R}/v19/p0_gpu_check/estimates_summary.csv").set_index("estimate")
for e in ea.index:
    for q in ["ten_foldmean_f1_mean", "ten_foldmean_f1_min", "ten_foldmean_f1_max", "ten_pooled_f1_mean", "ten_foldmean_acc_mean", "ten_pooled_acc_mean"]:
        vrow("v19 estimates (Tables 3, S20-S21)", e, q, ea.loc[e, q], eb.loc[e, q])
ca = pd.read_csv(f"{R}/v19/comparisons_macro_f1.csv").set_index("id"); cb = pd.read_csv(f"{R}/v19/p0_gpu_check/comparisons_macro_f1.csv").set_index("id")
for c in ca.index:
    a, b = ca.loc[c], cb.loc[c]
    for m in ["f1", "acc"]:
        irow("v19 comparisons (Table 4, S22)", f"{c}: {a.candidate} vs {a.reference}", f"corrected resampled d {m}",
             (a[f"nb_d_{m}_pp"], a[f"nb_{m}_ci_lo_pp"], a[f"nb_{m}_ci_hi_pp"], a[f"nb_p_{m}"]), (b[f"nb_d_{m}_pp"], b[f"nb_{m}_ci_lo_pp"], b[f"nb_{m}_ci_hi_pp"], b[f"nb_p_{m}"]))
        vrow("v19 comparisons (Table 4, S22)", c, f"partitions_favouring_cand_{m}", a[f"partitions_favouring_cand_{m}"], b[f"partitions_favouring_cand_{m}"], count=True)
    if pd.notna(a.get("nb_p_f1_holm")): vrow("v19 comparisons (Table 4, S22)", c, "nb_p_f1_holm", a.nb_p_f1_holm, b.nb_p_f1_holm)
for kind in ["fixed", "nestedfam"]:
    oa = " > ".join(ea.loc[[f"{kind}_{m}" for m in ["thermal", "multispectral", "sound", "rgb"]]].ten_foldmean_f1_mean.sort_values(ascending=False).index.str.replace(f"{kind}_", ""))
    ob = " > ".join(eb.loc[[f"{kind}_{m}" for m in ["thermal", "multispectral", "sound", "rgb"]]].ten_foldmean_f1_mean.sort_values(ascending=False).index.str.replace(f"{kind}_", ""))
    V.append(dict(source="B5 pipeline ranking", item=kind, quantity=f"single-sensor order: {oa} | all-GPU: {ob}", registered=np.nan, all_gpu=np.nan, diff=float(oa != ob), diff_unit="order differs (1) / same (0)"))
# ---- v14
PF = pd.read_csv(f"{R}/v14/partition_per_fold.csv"); PS = pd.read_csv(f"{R}/v14/partition_sensitivity.csv").set_index("config")
C14 = pd.read_csv(f"{R}/v14/comparisons_v14.csv").set_index("id")
for name, parts in [("registered", REG), ("all_gpu", GPU)]:
    gp = PF[PF.partition.isin(parts)]
    agg = gp.groupby(["config", "partition"])[["accuracy", "macro_f1"]].mean().groupby("config").agg(["mean", "min", "max"])
    if name == "registered":
        for k in PS.index:
            for m, c in [("accuracy", "acc"), ("macro_f1", "f1")]:
                for s in ["mean", "min", "max"]: assert abs(agg.loc[k, (m, s)] - PS.loc[k, f"partitions10_{c}_{s}"]) < 1e-12
        A14 = agg
    else:
        for k in PS.index:
            for m, c in [("accuracy", "acc"), ("macro_f1", "f1")]:
                for s in ["mean", "min", "max"]: vrow("v14 partition_sensitivity (Table S13)", k, f"partitions10_{c}_{s}", A14.loc[k, (m, s)], agg.loc[k, (m, s)])
    nb = {}
    for cid, r in C14.iterrows():
        a = gp[gp.config == r.candidate].sort_values(["partition", "fold"]); b = gp[gp.config == r.reference].sort_values(["partition", "fold"])
        for m, c in [("accuracy", "acc"), ("macro_f1", "f1")]:
            x = common.stats4.nb_corrected_t(a[m].values - b[m].values, 0.25); nb[(cid, c)] = (100 * x["mean"], 100 * x["ci"][0], 100 * x["ci"][1], x["p"])
            if name == "registered": assert abs(nb[(cid, c)][0] - r[f"nb_d_{c}_pp"]) < 1e-9 and abs(nb[(cid, c)][1] - r[f"nb_{c}_ci_lo_pp"]) < 1e-9
    if name == "registered": NB14 = nb
    else:
        for (cid, c), v in nb.items(): irow("v14 comparisons (Table S14)", f"{cid}: {C14.loc[cid, 'candidate']} vs {C14.loc[cid, 'reference']}", f"corrected resampled d {c}", NB14[(cid, c)], v)
# ---- 50-fold single-sensor ranking
NC = pd.read_csv(f"{R}/v14/nested_choices.csv"); RS = pd.read_csv(f"{R}/v19/single_sensor_fold_ranking_summary.csv")
MODS = ["thermal", "multispectral", "sound", "rgb"]
for name, cnn0 in [("registered", "cpu"), ("all_gpu", "gpu")]:
    sel = NC[(NC.level == "selected_single") & ((NC.partition != "p0") | (NC.cnn == cnn0))]
    pf = PF[PF.partition.isin(REG if name == "registered" else GPU)]
    cnt = {"inner selection chose sound": int((sel.candidate == "sound").sum())}; assert len(sel) == 50
    for kind, suf in [("procedure", "nested_family"), ("development", "fixed")]:
        pv = pf[pf.config.isin([f"{m}|{suf}" for m in MODS])].pivot_table(index=["partition", "fold"], columns="config", values="macro_f1"); best = pv.idxmax(axis=1).str.split("|").str[0]
        for m in MODS: cnt[f"{kind}: highest outer-fold macro-F1 = {m}"] = int((best == m).sum())
    if name == "registered":
        assert all(cnt[q] == f for q, f in zip(RS.quantity, RS.folds)); CR = cnt
    else:
        for q in cnt: vrow("50-fold single-sensor ranking (v19)", q, "folds of 50", CR[q], cnt[q], count=True)
# ---- revision 1 label policy (shipped with both manifests)
LP = pd.read_csv(f"{R}/revision1/label_policy/across_partitions.csv")
for (s, tr, sc), g in LP.groupby(["session_set", "train", "score"]):
    a = g[g.manifest == "p0cpu_p1to9_gpu"].iloc[0]; b = g[g.manifest == "ten_gpu"].iloc[0]
    irow("revision 1 label policy (RA3)", f"{s} train={tr} score={sc}", "fusion minus sound, corrected resampled d f1", (a.nb_d_f1_pp, a.nb_ci_lo_pp, a.nb_ci_hi_pp, a.nb_p), (b.nb_d_f1_pp, b.nb_ci_lo_pp, b.nb_ci_hi_pp, b.nb_p))
# ---- B6b capture count
for f, src in [("capture_count_summary.csv", "B6b capture count")]:
    a = pd.read_csv(f"{RB}/b6_captures/{f}").set_index(["k", "estimate"]); b = pd.read_csv(f"{OUT}/capture_count_all_gpu/{f}").set_index(["k", "estimate"])
    for ix in a.index: vrow(src, f"{ix[1]} k={ix[0]}", "ten_f1_mean_over_draws", a.loc[ix, "ten_f1_mean_over_draws"], b.loc[ix, "ten_f1_mean_over_draws"])
a = pd.read_csv(f"{RB}/b6_captures/capture_count_contrasts.csv").set_index(["contrast", "metric"]); b = pd.read_csv(f"{OUT}/capture_count_all_gpu/capture_count_contrasts.csv").set_index(["contrast", "metric"])
for ix in a.index:
    if ix[1] == "macro_f1": irow("B6b capture count", ix[0], "corrected resampled d f1", tuple(a.loc[ix, ["d_pp", "ci_lo_pp", "ci_hi_pp"]]), tuple(b.loc[ix, ["d_pp", "ci_lo_pp", "ci_hi_pp"]]))
VV, II = pd.DataFrame(V), pd.DataFrame(I)
VV.to_csv(f"{OUT}/all_gpu_values.csv", index=False); II.to_csv(f"{OUT}/all_gpu_intervals.csv", index=False)
print("values", len(VV), "max |diff| macro-F1 means (pp):", round(VV[VV.quantity.str.contains("f1_mean")]["diff"].abs().max(), 2))
print("intervals", len(II), "same rule:", int(II.same_rule.sum()), "of", len(II)); print(II[~II.same_rule][["source", "item", "quantity", "registered_lo_pp", "registered_hi_pp", "all_gpu_lo_pp", "all_gpu_hi_pp"]].round(2).to_string())
