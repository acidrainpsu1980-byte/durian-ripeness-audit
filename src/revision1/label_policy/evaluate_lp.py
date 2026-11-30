"""RA3 (docs/ANALYSIS_PLAN_revision1.md): label policy -- evaluation of the refits (post hoc sensitivity analysis).

  python src/revision1/label_policy/evaluate_lp.py partitions   (a) ten partitions x three sets x four train/score cells
  python src/revision1/label_policy/evaluate_lp.py controls     (c) 20 matched random-removal draws per set, primary partition
  python src/revision1/label_policy/evaluate_lp.py lobo         (b) CDR-RO, F3, R6 leave-one-batch-out, refitted without each set
  python src/revision1/label_policy/evaluate_lp.py lobo_controls   addition to the plan (DEVIATIONS.md): the 20 matched random-removal
                                                                draws of each set applied to the leave-one-batch-out arms
  python src/revision1/label_policy/evaluate_lp.py lobo_seeds      addition to the plan (DEVIATIONS.md, E): seed variability of the
                                                                leave-one-batch-out knock CNN (seeds 1-5 and the shipped seed 42)
Inputs in $LP_OUT (default results/revision1/label_policy): fits/, fits_ctrl/ (classical_fits.py), cnn_recording_probs.parquet
(cnn_label.py + cnn_pack.py, GPU), f3_sessions.parquet (f3_label.py), control_sessions.csv (prepare_lists.py).
Output tables go to $LP_TABLES (default = $LP_OUT).

Cells (train / score): all/all = primary policy; all/without = score-only exclusion; without/without = retrained; without/all =
models trained without the set, scored on every session including the removed ones (against their common label).
Sound = knock CNN, thermal = SVM-RBF, RGB = EfficientNet-B0 probe, fusion = equal-weight mean of the three session probabilities.
Statistic: pooled session macro-F1 of fusion minus sound. Per partition: fruit-cluster bootstrap 95% CI (2,000 resamples, seed 42;
conditional on the fitted predictions). Across partitions: mean, SD, range and sign count of the ten pooled differences, and the
corrected resampled t interval (Nadeau-Bengio, 10 x 5 fold differences in macro-F1, n_test/n_train = 0.25) as in
src/nested_selection/primary_metric.py (the interval of the main text).
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lp_common as lp
import cands, nsel, stats4

OUT = lp.OUT; TAB = os.environ.get("LP_TABLES", OUT); CLS = lp.CLS; SETS = lp.SETS
N_BOOT, SEED, TEST_FRAC = 2000, 42, 0.25
CELLS = [("all", "all"), ("all", "without"), ("without", "without"), ("without", "all")]
_META = {}


def meta(mod):
    if mod not in _META: _META[mod] = cands.load(mod)[0]
    return _META[mod]


def frame():
    so = pd.read_parquet("results/v17/matched_space_session_oof.parquet"); so = so[so.partition == "p0cpu"]
    base = so[so.estimate == "fixed_sound"].sort_values("session_id").set_index("session_id")
    return base.index.values, base.y.values.astype(int), base.fruit_id.values.astype(int), so


def classical_sessions(path, mod):
    z = np.load(path, allow_pickle=True); m = meta(mod); assert (z["files"].astype(str) == m.file.values.astype(str)).all()
    t = pd.DataFrame(z["outer"], columns=CLS); t["session_id"] = m.session_id.astype(str).values
    return t.dropna().groupby("session_id")[CLS].mean()


def sound_sessions_rec(R, variant, split):
    """recording probabilities (cnn_pack.py) -> session mean over the verified recordings, as retrain_without_questionable._sound_sessions"""
    g = R[(R.variant == variant) & (R.split == split)].set_index("file")[CLS]; assert len(g), (variant, split)
    m = meta("sound"); rec = g.reindex(m.file.values); assert rec.notna().all().all()
    rec["session_id"] = m.session_id.astype(str).values
    return rec.groupby("session_id")[CLS].mean()


def sound_sessions_knock(files):
    """shipped knock-level arrays (five outer folds) -> recording mean -> session mean (same path as the package)"""
    kn = pd.read_parquet("intermediate_v14/features_sound_knocks.parquet")[["file"]]; ok = np.full((len(kn), 3), np.nan)
    for f in files:
        a = np.load(f); ok[~np.isnan(a[:, 0])] = a[~np.isnan(a[:, 0])]
    m = meta("sound"); t = pd.DataFrame(ok, columns=CLS); t["file"] = kn.file.values
    rec = t.groupby("file")[CLS].mean().reindex(m.file.values); rec["session_id"] = m.session_id.astype(str).values
    return rec.groupby("session_id")[CLS].mean()


def scores(y, p, fold):
    fa = [accuracy_score(y[fold == k], p[fold == k]) for k in range(5)]; ff = [f1_score(y[fold == k], p[fold == k], average="macro") for k in range(5)]
    rc = recall_score(y, p, average=None, labels=[0, 1, 2])
    return dict(pooled_acc=accuracy_score(y, p), pooled_f1=f1_score(y, p, average="macro"), foldmean_acc=np.mean(fa), foldmean_f1=np.mean(ff),
                recall_U=rc[0], recall_R=rc[1], recall_O=rc[2], n_errors=int((p != y).sum())), np.array(ff)


def _f1_from_counts(TP, PP, TT):
    """macro-F1 as sklearn f1_score(average='macro') with default labels: mean over the classes present in y_true or y_pred"""
    den = PP + TT; f = np.where(den > 0, 2 * TP / np.maximum(den, 1), 0.0); return f.sum(-1) / np.maximum((den > 0).sum(-1), 1)


def fruit_bootstrap(y, p_ref, p_cand, fruit, n_boot=N_BOOT, seed=SEED):
    """same resamples as stats4.fruit_bootstrap (rng.choice over the sorted fruits), computed from per-fruit counts"""
    cl = np.unique(fruit); fi = np.searchsorted(cl, fruit); rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(np.searchsorted(cl, rng.choice(cl, len(cl), replace=True)), minlength=len(cl)) for _ in range(n_boot)]).astype(float)
    def counts(p):
        TP = np.zeros((len(cl), 3)); PP = np.zeros((len(cl), 3)); TT = np.zeros((len(cl), 3))
        for c in range(3):
            np.add.at(TP[:, c], fi, ((p == c) & (y == c)).astype(float)); np.add.at(PP[:, c], fi, (p == c).astype(float)); np.add.at(TT[:, c], fi, (y == c).astype(float))
        return TP, PP, TT
    (a, b, t), (a2, b2, _) = counts(p_cand), counts(p_ref)
    df = _f1_from_counts(W @ a, W @ b, W @ t) - _f1_from_counts(W @ a2, W @ b2, W @ t)
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return q(df)


def compare(y, ps, pt, fruit, fold):
    lo, hi = fruit_bootstrap(y, ps, pt, fruit)
    ff = lambda p: np.array([f1_score(y[fold == k], p[fold == k], average="macro") for k in range(5)])
    dk = ff(pt) - ff(ps)
    return dict(pooled_d_f1_pp=100 * (f1_score(y, pt, average="macro") - f1_score(y, ps, average="macro")), boot_d_f1_lo_pp=100 * lo, boot_d_f1_hi_pp=100 * hi,
                pooled_d_acc_pp=100 * (accuracy_score(y, pt) - accuracy_score(y, ps)), foldmean_d_f1_pp=100 * dk.mean(),
                sound_only_correct=int(((ps == y) & (pt != y)).sum()), fusion_only_correct=int(((ps != y) & (pt == y)).sum()),
                sessions_changed=int((ps != pt).sum())), dk


def arms_for(P, variant, R, cpu_dir=None, fits_root=None):
    """session probabilities of sound, thermal, rgb and their mean for one partition and one training variant"""
    sid = frame()[0]; fr = fits_root or f"{OUT}/fits/{P if P != 'p0cpu' else 'p0'}/{variant}"
    d = {"sound": (sound_sessions_knock([f"{cpu_dir}/cnn_common_outer_{k}.npy" for k in range(5)]) if cpu_dir else
                   sound_sessions_rec(R, variant, P)).loc[sid].values}
    for mod, cand in lp.MODELS: d[mod] = classical_sessions(f"{fr}/{mod}__{cand}.npz", mod).loc[sid].values
    d["tsr_mean"] = nsel.combine([d[m] for m in ("thermal", "sound", "rgb")], "mean")
    return d


# ====================================================================================================== (a) partitions
def partitions():
    Q = lp.question_sets().set_index("session_id"); PT = lp.partitions(); sid, y, fruit, so = frame()
    R = pd.read_parquet(f"{OUT}/cnn_recording_probs.parquet"); ident = {}
    # ---- controls
    # (1) GPU refit with the unchanged exclusion list vs the shipped ten-partition GPU fits (session probabilities)
    for P in lp.PARTS:
        a = sound_sessions_rec(R, "none", P).loc[sid].values
        b = sound_sessions_knock([f"intermediate_v14/cnn/cnn_{P}_outer_{k}.npy" for k in range(5)]).loc[sid].values
        ident[f"gpu_none_vs_shipped_gpu_session_prob_max_abs_diff|{P}"] = float(np.abs(a - b).max())
        ident[f"gpu_none_vs_shipped_gpu_sessions_with_other_argmax|{P}"] = int((a.argmax(1) != b.argmax(1)).sum())
    # (2) CPU-CNN path: shipped session probabilities of the primary partition (results/v17) and results/v20 reproduced
    Pv17 = lambda e: so[so.estimate == e].set_index("session_id").loc[sid, CLS].values
    cpu = {"none": arms_for("p0cpu", "none", R, cpu_dir="intermediate_v14/cnn_cpu_p0")}
    for k_, e in [("sound", "fixed_sound"), ("thermal", "fixed_thermal"), ("rgb", "fixed_rgb"), ("tsr_mean", "fixed_thermal+sound+rgb|mean")]:
        d = float(np.abs(cpu["none"][k_] - Pv17(e)).max()); ident[f"p0cpu_none_vs_v17_session_prob_max_abs_diff|{k_}"] = d; assert d < 1e-12, (k_, d)
    for s in SETS: cpu[s] = arms_for("p0cpu", s, R, cpu_dir=f"results/v20/cnn/{s}")
    for s in ["none"] + SETS:      # classical refits of this run vs the shipped results/v20 fits (primary partition)
        for mod, cand in lp.MODELS:
            a = np.load(f"{OUT}/fits/p0/{s}/{mod}__{cand}.npz", allow_pickle=True)["outer"]; b = np.load(f"results/v20/fits/{s}/{mod}__{cand}.npz", allow_pickle=True)["outer"]
            d = float(np.nanmax(np.abs(a - b))); ident[f"classical_p0_vs_v20_capture_prob_max_abs_diff|{s}|{mod}"] = d; assert d == 0.0, (s, mod, d)
    # ---- cells
    rows, comp, fd = [], [], {}
    for P in ["p0cpu"] + lp.PARTS:
        fold = pd.Series(fruit).map(PT["p0" if P == "p0cpu" else P]).values.astype(int)
        A = {v: (cpu[v] if P == "p0cpu" else arms_for(P, v, R)) for v in ["none"] + SETS}
        for s in SETS:
            inset = Q.loc[sid, f"q_{s}"].values
            for tr, sc in CELLS:
                d = A["none" if tr == "all" else s]; ev = np.ones(len(sid), bool) if sc == "all" else ~inset
                pr = {c: d[c][ev].argmax(1) for c in d}
                for c, p in pr.items():
                    r, _ = scores(y[ev], p, fold[ev]); rows.append(dict(partition=P, session_set=s, train=tr, score=sc, n_sessions=int(ev.sum()), config=c, **r))
                r, dk = compare(y[ev], pr["sound"], pr["tsr_mean"], fruit[ev], fold[ev])
                comp.append(dict(partition=P, session_set=s, train=tr, score=sc, n_sessions=int(ev.sum()), **r)); fd[(P, s, tr, sc)] = dk
    Rw = pd.DataFrame(rows); C = pd.DataFrame(comp)
    # ---- reproduction of results/v20 (primary partition, CPU knock CNN): results.csv and comparisons.csv
    v20r = pd.read_csv("results/v20/results.csv"); v20c = pd.read_csv("results/v20/comparisons.csv"); v20c = v20c[v20c.comparison == "fusion_vs_sound"]
    mx = 0.0; mxc = 0.0
    for _, r in v20r.iterrows():
        tr, sc = ("all", "without") if r.training == "score_only" else ("without", "without")
        g = Rw[(Rw.partition == "p0cpu") & (Rw.session_set == r.session_set) & (Rw.train == tr) & (Rw.score == sc) & (Rw.config == r.config)].iloc[0]
        mx = max(mx, max(abs(g[c] - r[c]) for c in ["pooled_acc", "pooled_f1", "foldmean_acc", "foldmean_f1", "recall_U", "recall_R", "recall_O", "n_errors"]))
    for _, r in v20c.iterrows():
        tr = "all" if "score_only" in r.candidate else "without"
        g = C[(C.partition == "p0cpu") & (C.session_set == r.session_set) & (C.train == tr) & (C.score == "without")].iloc[0]
        mxc = max(mxc, max(abs(g[c] - r[c]) for c in ["pooled_d_f1_pp", "boot_d_f1_lo_pp", "boot_d_f1_hi_pp", "pooled_d_acc_pp", "foldmean_d_f1_pp", "sessions_changed"]),
                  abs(g.sound_only_correct - r.ref_only), abs(g.fusion_only_correct - r.cand_only))
    ident["v20_results_csv_max_abs_diff"] = float(mx); ident["v20_comparisons_csv_max_abs_diff"] = float(mxc); assert mx < 1e-9 and mxc < 1e-9, (mx, mxc)
    # ---- across partitions
    v19 = pd.read_csv("results/v19/comparisons_macro_f1.csv").set_index("id").loc["H1"]; summ = []
    for man, parts in [("ten_gpu", lp.PARTS), ("p0cpu_p1to9_gpu", ["p0cpu"] + lp.PARTS[1:])]:
        for s in SETS:
            for tr, sc in CELLS:
                g = C[C.partition.isin(parts) & (C.session_set == s) & (C.train == tr) & (C.score == sc)].set_index("partition").loc[parts]
                d50 = np.concatenate([fd[(P, s, tr, sc)] for P in parts]); nb = stats4.nb_corrected_t(d50, TEST_FRAC); v = g.pooled_d_f1_pp.values
                f1 = lambda c: Rw[Rw.partition.isin(parts) & (Rw.session_set == s) & (Rw.train == tr) & (Rw.score == sc) & (Rw.config == c)].pooled_f1.mean()
                fm = np.array([fd[(P, s, tr, sc)].mean() for P in parts])
                summ.append(dict(manifest=man, session_set=s, train=tr, score=sc, n_sessions=int(g.n_sessions.iloc[0]), sound_pooled_f1_mean=f1("sound"), fusion_pooled_f1_mean=f1("tsr_mean"),
                                 pooled_d_f1_pp_mean=v.mean(), pooled_d_f1_pp_sd=v.std(ddof=1), pooled_d_f1_pp_min=v.min(), pooled_d_f1_pp_max=v.max(),
                                 partitions_positive=int((v > 0).sum()), partitions_zero=int((v == 0).sum()), partitions_negative=int((v < 0).sum()),
                                 partitions_boot_ci_excludes_zero=int(((g.boot_d_f1_lo_pp > 0) | (g.boot_d_f1_hi_pp < 0)).sum()),
                                 nb_d_f1_pp=100 * nb["mean"], nb_ci_lo_pp=100 * nb["ci"][0], nb_ci_hi_pp=100 * nb["ci"][1], nb_p=nb["p"],
                                 nb_ci_excludes_zero=bool(nb["ci"][0] > 0 or nb["ci"][1] < 0), foldmean_partitions_positive=int((fm > 0).sum())))
                if man == "p0cpu_p1to9_gpu" and (tr, sc) == ("all", "all") and s == SETS[0]:   # the main-text H1 interval reproduced (results/v19)
                    d = max(abs(100 * nb["mean"] - v19.nb_d_f1_pp), abs(100 * nb["ci"][0] - v19.nb_f1_ci_lo_pp), abs(100 * nb["ci"][1] - v19.nb_f1_ci_hi_pp))
                    ident["v19_H1_corrected_interval_max_abs_diff_pp"] = float(d); assert d < 1e-9, d
    S = pd.DataFrame(summ)
    # ---- effect of retraining on the same scored sessions: (fusion - sound) retrained minus (fusion - sound) score-only
    eff = []
    for man, parts in [("ten_gpu", lp.PARTS), ("p0cpu_p1to9_gpu", ["p0cpu"] + lp.PARTS[1:])]:
        for s in SETS:
            g = lambda tr, col, tab=C: tab[tab.partition.isin(parts) & (tab.session_set == s) & (tab.train == tr) & (tab.score == "without")].set_index("partition").loc[parts, col].values
            v = g("without", "pooled_d_f1_pp") - g("all", "pooled_d_f1_pp")
            d50 = np.concatenate([fd[(P, s, "without", "without")] - fd[(P, s, "all", "without")] for P in parts]); nb = stats4.nb_corrected_t(d50, TEST_FRAC)
            pf = lambda tr, c: Rw[Rw.partition.isin(parts) & (Rw.session_set == s) & (Rw.train == tr) & (Rw.score == "without") & (Rw.config == c)].set_index("partition").loc[parts, "pooled_f1"].values
            ds = 100 * (pf("without", "sound") - pf("all", "sound")); dt = 100 * (pf("without", "tsr_mean") - pf("all", "tsr_mean"))
            eff.append(dict(manifest=man, session_set=s, change_in_gain_pp_mean=v.mean(), change_in_gain_pp_sd=v.std(ddof=1), change_in_gain_pp_min=v.min(), change_in_gain_pp_max=v.max(),
                            partitions_positive=int((v > 0).sum()), partitions_negative=int((v < 0).sum()), nb_change_pp=100 * nb["mean"], nb_ci_lo_pp=100 * nb["ci"][0],
                            nb_ci_hi_pp=100 * nb["ci"][1], nb_p=nb["p"], sound_f1_change_pp_mean=ds.mean(), sound_f1_change_pp_min=ds.min(), sound_f1_change_pp_max=ds.max(),
                            sound_partitions_lower=int((ds < 0).sum()), fusion_f1_change_pp_mean=dt.mean(), fusion_f1_change_pp_min=dt.min(), fusion_f1_change_pp_max=dt.max(),
                            fusion_partitions_lower=int((dt < 0).sum())))
    E = pd.DataFrame(eff)
    retr = S[(S.manifest == "ten_gpu") & (S.train == "without") & (S.score == "without")]
    rule = {"sets_with_corrected_interval_excluding_zero_retrained_ten_gpu": int(retr.nb_ci_excludes_zero.sum()),
            "retrained_gain_consistent_across_partitions": bool(retr.nb_ci_excludes_zero.sum() >= 2),
            "same_rule_with_p0cpu_manifest": int(S[(S.manifest == "p0cpu_p1to9_gpu") & (S.train == "without") & (S.score == "without")].nb_ci_excludes_zero.sum())}
    os.makedirs(TAB, exist_ok=True)
    Rw.to_csv(f"{TAB}/partition_cells.csv", index=False); C.to_csv(f"{TAB}/partition_fusion_minus_sound.csv", index=False); S.to_csv(f"{TAB}/across_partitions.csv", index=False)
    E.to_csv(f"{TAB}/retraining_effect.csv", index=False)
    json.dump({"identity": ident, "wording_rule": rule}, open(f"{TAB}/partitions_controls.json", "w"), indent=1)
    c = ["manifest", "session_set", "train", "score", "pooled_d_f1_pp_mean", "pooled_d_f1_pp_min", "pooled_d_f1_pp_max", "partitions_positive", "nb_d_f1_pp", "nb_ci_lo_pp", "nb_ci_hi_pp", "nb_p"]
    print(S[c].round(2).to_string(index=False)); print(E.round(2).T.to_string()); print(rule)
    print({k: v for k, v in ident.items() if "|" not in k}); print("gpu none vs shipped gpu, max over partitions:", max(v for k, v in ident.items() if k.startswith("gpu_none_vs_shipped_gpu_session_prob")))


# ====================================================================================================== (c) controls
def controls():
    Q = lp.question_sets().set_index("session_id"); PT = lp.partitions(); sid, y, fruit, so = frame()
    R = pd.read_parquet(f"{OUT}/cnn_recording_probs.parquet"); D = pd.read_csv(f"{OUT}/control_sessions.csv")
    fold = pd.Series(fruit).map(PT["p0"]).values.astype(int); rows, summ = [], []
    def one(d, ev):
        ps, pt = d["sound"][ev].argmax(1), d["tsr_mean"][ev].argmax(1)
        return dict(sound_pooled_f1=f1_score(y[ev], ps, average="macro"), fusion_pooled_f1=f1_score(y[ev], pt, average="macro"),
                    fusion_minus_sound_pooled_f1_pp=100 * (f1_score(y[ev], pt, average="macro") - f1_score(y[ev], ps, average="macro")),
                    sound_errors=int((ps != y[ev]).sum()), fusion_errors=int((pt != y[ev]).sum()))
    v20 = pd.read_csv("results/v20/comparisons.csv"); v20 = v20[(v20.comparison == "fusion_vs_sound")].set_index(["session_set", "candidate"])
    for s in SETS:
        ev = ~Q.loc[sid, f"q_{s}"].values
        ref = {"score_only_gpu": one(arms_for("p0", "none", R), ev), "questionable_removed_gpu": one(arms_for("p0", s, R), ev),
               "questionable_removed_cpu_shipped": one(arms_for("p0cpu", s, R, cpu_dir=f"results/v20/cnn/{s}"), ev)}
        assert abs(ref["questionable_removed_cpu_shipped"]["fusion_minus_sound_pooled_f1_pp"] - v20.loc[(s, "tsr_mean (retrained)"), "pooled_d_f1_pp"]) < 1e-9
        for k_, r in ref.items(): rows.append(dict(session_set=s, arm=k_, draw=0, seed=np.nan, n_removed=0 if k_ == "score_only_gpu" else int(Q[f"q_{s}"].sum()), n_scored=int(ev.sum()), **r))
        dv = []
        for i in range(1, lp.N_DRAWS + 1):
            v = f"ctrl_{s}_d{i:02d}"; d = arms_for("p0", v, R, fits_root=f"{OUT}/fits_ctrl/{s}/d{i:02d}"); r = one(d, ev); dv.append(r)
            rows.append(dict(session_set=s, arm="random_removed_gpu", draw=i, seed=lp.SEED0 + i, n_removed=int(((D.set == s) & (D.draw == i)).sum()), n_scored=int(ev.sum()), **r))
        for stat in ["fusion_minus_sound_pooled_f1_pp", "sound_pooled_f1", "fusion_pooled_f1"]:
            x = np.array([r[stat] for r in dv]); q = {k_: ref[k_][stat] for k_ in ref}
            summ.append(dict(session_set=s, statistic=stat, n_draws=len(x), draws_mean=x.mean(), draws_sd=x.std(ddof=1), draws_min=x.min(), draws_q25=np.percentile(x, 25),
                             draws_median=np.median(x), draws_q75=np.percentile(x, 75), draws_max=x.max(), score_only_gpu=q["score_only_gpu"],
                             questionable_removed_gpu=q["questionable_removed_gpu"], draws_at_or_above_questionable_gpu=int((x >= q["questionable_removed_gpu"] - 1e-12).sum()),
                             questionable_removed_cpu_shipped=q["questionable_removed_cpu_shipped"],
                             draws_at_or_above_questionable_cpu_shipped=int((x >= q["questionable_removed_cpu_shipped"] - 1e-12).sum())))
    os.makedirs(TAB, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{TAB}/control_draws.csv", index=False); S = pd.DataFrame(summ); S.to_csv(f"{TAB}/control_summary.csv", index=False)
    # the three shipped draws of the strictest set (CPU knock CNN, seeds 1-3), kept as reported, not counted among the 20
    sh = pd.read_csv("results/v20/control_results.csv"); sh = sh[sh.config == "tsr_mean"][["training", "pooled_f1", "fusion_minus_sound_pooled_f1_pp"]]
    sh.to_csv(f"{TAB}/control_shipped_three_draws.csv", index=False)
    print(S[S.statistic == "fusion_minus_sound_pooled_f1_pp"].drop(columns=["statistic"]).round(2).T.to_string())


# ====================================================================================================== (b) leave-one-batch-out
def lobo():
    sys.path.insert(0, os.path.join(HERE, "..", "..", "foundation")); import round5 as r5
    ev = r5.ev; B = r5.B; Q = lp.question_sets().set_index("session_id")
    d, T, A, pop, lab, fb, ff = r5.context(); pop = np.asarray(pop)
    y = T.loc[pop, "y"].values.astype(int); fruit = T.loc[pop, "fruit_id"].values.astype(int); bat = T.loc[pop, "Maturity_Stage"].values
    R = pd.read_parquet(f"{OUT}/cnn_recording_probs.parquet"); F3 = pd.read_parquet(f"{OUT}/f3_sessions.parquet")
    man = pd.read_csv("data/sound_recording_manifest.csv").set_index("file"); base = set(open("data/sound_exclude_wrong_session.txt").read().split())
    def cdr(variant):                                  # cnn_adapt.to_sessions: verified recordings -> session mean; gated argmax over Ripe/Overripe
        g = R[(R.variant == variant) & (R.split == "lobo")]; g = g[~g.file.isin(base)].copy(); g["session_id"] = g.file.map(man.session_id); assert g.session_id.notna().all()
        return g.groupby("session_id")[CLS].mean()
    gate = lambda S_: 1 + S_.loc[pop, ["p_Ripe", "p_Overripe"]].values.argmax(1)
    def f3(variant):
        P6 = F3[F3.variant == variant].assign(model="F3", split="lobo")
        e = P6[P6.role == "endpoint"].set_index("session_id"); r6, info = r5._anchored(P6, "F3", pop, bat)
        return 1 + e.loc[pop, ["p_Ripe", "p_Overripe"]].values.argmax(1), r6, info
    L1 = pd.read_parquet("results/v21/lobo_cnn_sessions.parquet"); cpu_s = L1[L1.variant == "M0"].set_index("session_id")
    preds = {"none": {"CDR_RO_cpu_shipped": gate(cpu_s), "CDR_RO": gate(cdr("none"))}}; shifts = {}
    preds["none"]["F3"], preds["none"]["R6"], shifts["none"] = f3("none")
    for s in SETS:
        preds[s] = {"CDR_RO": gate(cdr(s))}; preds[s]["F3"], preds[s]["R6"], shifts[s] = f3(s)
    # ---- controls: registered numbers reproduced from the refits with the unchanged training set
    S6 = pd.read_csv("results/round6/scores.csv").query("split == 'lobo' and batch == 'pooled'").set_index("model").macro_f1_RO
    P6r = pd.read_csv("results/round6/primary_contrast.csv").iloc[0]; ident = {}
    for m, k_ in [("CDR_RO", "CDR_RO_cpu_shipped"), ("F3", "F3"), ("R6", "R6")]:
        dd = abs(ev.endpoint_scores(y, preds["none"][k_])["macro_f1_RO"] - S6[m]); ident[f"registered_{m}_macro_f1_RO_abs_diff"] = float(dd); assert dd < 1e-9, (m, dd)
    r = ev.paired(y, preds["none"]["CDR_RO_cpu_shipped"], preds["none"]["R6"], fruit)
    dd = max(abs(r[c] - P6r[c]) for c in ["d_f1_pp", "ci_f1_lo_pp", "ci_f1_hi_pp", "p_perm"]); ident["registered_R6_vs_CDR_RO_contrast_max_abs_diff"] = float(dd); assert dd < 1e-9, dd
    g_cpu = cpu_s.loc[pop, CLS].values; g_gpu = cdr("none").loc[pop, CLS].values
    ident["CDR_RO_gpu_none_vs_cpu_shipped_session_prob_max_abs_diff"] = float(np.abs(g_cpu - g_gpu).max())
    ident["CDR_RO_gpu_none_vs_cpu_shipped_gated_predictions_changed_of_104"] = int((preds["none"]["CDR_RO"] != preds["none"]["CDR_RO_cpu_shipped"]).sum())
    # ---- cells
    rows, con, popn = [], [], []
    for s in SETS:
        inset = Q.loc[pop, f"q_{s}"].values
        for b in B + ["pooled"]:
            k = (bat == b) if b != "pooled" else np.ones(len(pop), bool)
            popn.append(dict(session_set=s, batch=b, endpoint_sessions=int(k.sum()), in_set=int((k & inset).sum()), in_set_ripe=int((k & inset & (y == 1)).sum()),
                             in_set_overripe=int((k & inset & (y == 2)).sum()), scored_without=int((k & ~inset).sum()),
                             scored_without_ripe=int((k & ~inset & (y == 1)).sum()), scored_without_overripe=int((k & ~inset & (y == 2)).sum())))
        for tr, sc in CELLS:
            P = preds["none" if tr == "all" else s]; evm = np.ones(len(pop), bool) if sc == "all" else ~inset
            for arm, p in P.items():
                for b in ["pooled"] + B:
                    k = evm & ((bat == b) if b != "pooled" else True)
                    rows.append(dict(session_set=s, train=tr, score=sc, arm=arm, batch=b, **ev.endpoint_scores(y[k], p[k])))
            refs = ["CDR_RO"] + (["CDR_RO_cpu_shipped"] if tr == "all" else [])
            for ref in refs:
                for cand in ["R6", "F3"]:
                    r = ev.paired(y[evm], P[ref][evm], P[cand][evm], fruit[evm])
                    con.append(dict(session_set=s, train=tr, score=sc, contrast=f"{cand} - CDR_RO", reference_knock_cnn="gpu_refit" if ref == "CDR_RO" else "cpu_shipped",
                                    n_sessions=int(evm.sum()), n_fruits=int(len(np.unique(fruit[evm]))), **r,
                                    meets_registered_criterion=bool(r["d_f1_pp"] >= 3 and r["ci_f1_lo_pp"] > 0 and r["p_perm"] < 0.05)))
            r = ev.paired(y[evm], P["F3"][evm], P["R6"][evm], fruit[evm])
            con.append(dict(session_set=s, train=tr, score=sc, contrast="R6 - F3", reference_knock_cnn="not_applicable", n_sessions=int(evm.sum()),
                            n_fruits=int(len(np.unique(fruit[evm]))), **r, meets_registered_criterion=bool(r["d_f1_pp"] >= 3 and r["ci_f1_lo_pp"] > 0 and r["p_perm"] < 0.05)))
    os.makedirs(TAB, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{TAB}/lobo_scores.csv", index=False); Cn = pd.DataFrame(con); Cn.to_csv(f"{TAB}/lobo_contrasts.csv", index=False)
    pd.DataFrame(popn).to_csv(f"{TAB}/lobo_population.csv", index=False)
    sh = [dict(variant=v, held_out=b, **i) for v, d_ in shifts.items() for b, i in d_.items()]; pd.DataFrame(sh).to_csv(f"{TAB}/lobo_r6_shifts.csv", index=False)
    json.dump({"identity": ident}, open(f"{TAB}/lobo_controls.json", "w"), indent=1)
    print(Cn[["session_set", "train", "score", "contrast", "reference_knock_cnn", "n_sessions", "d_f1_pp", "ci_f1_lo_pp", "ci_f1_hi_pp", "p_perm"]].round(2).to_string(index=False)); print(ident)


def lobo_controls():
    """Deletion variability of the leave-one-batch-out arms (not in the plan; added after (b) showed that CDR-RO changes strongly when
    refitted). For each set and draw: CDR-RO (GPU knock CNN), F3 and R6 trained without the matched random sessions (the questionable
    sessions stay in training), scored on the 104 endpoint sessions and on the endpoint sessions outside the set."""
    sys.path.insert(0, os.path.join(HERE, "..", "..", "foundation")); import round5 as r5
    ev = r5.ev; Q = lp.question_sets().set_index("session_id")
    d, T, A, pop, lab, fb, ff = r5.context(); pop = np.asarray(pop)
    y = T.loc[pop, "y"].values.astype(int); bat = T.loc[pop, "Maturity_Stage"].values
    R = pd.read_parquet(f"{OUT}/cnn_recording_probs.parquet"); R = R[R.split == "lobo"]
    F3 = pd.concat([pd.read_parquet(f"{OUT}/f3_sessions.parquet"), pd.read_parquet(f"{OUT}/f3_ctrl_sessions.parquet")], ignore_index=True)
    man = pd.read_csv("data/sound_recording_manifest.csv").set_index("file"); base = set(open("data/sound_exclude_wrong_session.txt").read().split())
    R = R[~R.file.isin(base)].copy(); R["session_id"] = R.file.map(man.session_id)
    def arms(v):
        g = R[R.variant == v].groupby("session_id")[CLS].mean(); assert len(g), v
        P6 = F3[F3.variant == v].assign(model="F3", split="lobo"); e = P6[P6.role == "endpoint"].set_index("session_id")
        return {"CDR_RO": 1 + g.loc[pop, ["p_Ripe", "p_Overripe"]].values.argmax(1), "F3": 1 + e.loc[pop, ["p_Ripe", "p_Overripe"]].values.argmax(1),
                "R6": r5._anchored(P6, "F3", pop, bat)[0]}
    f1 = lambda p, k: ev.endpoint_scores(y[k], p[k])["macro_f1_RO"]
    def stats(P, k):
        r = {f"{a}_macro_f1_RO": f1(P[a], k) for a in P}
        r["R6_minus_CDR_RO_pp"] = 100 * (r["R6_macro_f1_RO"] - r["CDR_RO_macro_f1_RO"]); r["F3_minus_CDR_RO_pp"] = 100 * (r["F3_macro_f1_RO"] - r["CDR_RO_macro_f1_RO"]); return r
    rows, summ = [], []; none = arms("none")
    for s in SETS:
        inset = Q.loc[pop, f"q_{s}"].values; qa = arms(s)
        for sc, k in [("all", np.ones(len(pop), bool)), ("without", ~inset)]:
            ref = {"trained_all": stats(none, k), "questionable_removed": stats(qa, k)}
            for a, r in ref.items(): rows.append(dict(session_set=s, score=sc, n_sessions=int(k.sum()), arm=a, draw=0, **r))
            dv = []
            for i in range(1, lp.N_DRAWS + 1):
                r = stats(arms(f"ctrl_{s}_d{i:02d}"), k); dv.append(r); rows.append(dict(session_set=s, score=sc, n_sessions=int(k.sum()), arm="random_removed", draw=i, **r))
            for st in dv[0]:
                x = np.array([r[st] for r in dv]); q = ref["questionable_removed"][st]
                summ.append(dict(session_set=s, score=sc, n_sessions=int(k.sum()), statistic=st, n_draws=len(x), draws_mean=x.mean(), draws_sd=x.std(ddof=1), draws_min=x.min(),
                                 draws_q25=np.percentile(x, 25), draws_median=np.median(x), draws_q75=np.percentile(x, 75), draws_max=x.max(),
                                 trained_all=ref["trained_all"][st], questionable_removed=q, draws_at_or_above_questionable=int((x >= q - 1e-12).sum()),
                                 draws_at_or_below_questionable=int((x <= q + 1e-12).sum())))
    os.makedirs(TAB, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{TAB}/lobo_control_draws.csv", index=False); S = pd.DataFrame(summ); S.to_csv(f"{TAB}/lobo_control_summary.csv", index=False)
    print(S.drop(columns=["n_draws", "draws_q25", "draws_q75"]).round(3).to_string(index=False))


def lobo_seeds():
    """Seed variability of the batch-held-out knock CNN (addition E of DEVIATIONS.md, requested by the lead on 30 November 2026 after the
    planned results had been seen). The M0 network behind CDR-RO is refitted on GPU with seeds 1-5 in addition to the shipped seed 42,
    with the unchanged training set and with each exclusion set removed from training. F3 and R6 have no seed (deterministic logistic
    probes), so R6 - CDR-RO and F3 - CDR-RO vary with the CNN seed only. Contrasts: ev.paired (fruit-cluster bootstrap, 2,000, seed 42)."""
    sys.path.insert(0, os.path.join(HERE, "..", "..", "foundation")); import round5 as r5
    ev = r5.ev; B = r5.B; Q = lp.question_sets().set_index("session_id")
    d, T, A, pop, lab, fb, ff = r5.context(); pop = np.asarray(pop)
    y = T.loc[pop, "y"].values.astype(int); fruit = T.loc[pop, "fruit_id"].values.astype(int); bat = T.loc[pop, "Maturity_Stage"].values
    R = pd.read_parquet(f"{OUT}/cnn_recording_probs.parquet"); R = R[(R.split == "lobo") & R.variant.isin(["none"] + SETS)].assign(seed=42)
    R = pd.concat([R, pd.read_parquet(f"{OUT}/cnn_seed_recording_probs.parquet")], ignore_index=True)
    F3 = pd.read_parquet(f"{OUT}/f3_sessions.parquet")
    man = pd.read_csv("data/sound_recording_manifest.csv").set_index("file"); base = set(open("data/sound_exclude_wrong_session.txt").read().split())
    R = R[~R.file.isin(base)].copy(); R["session_id"] = R.file.map(man.session_id); seeds = sorted(int(x) for x in R.seed.unique()); assert seeds == [1, 2, 3, 4, 5, 42], seeds
    cpu = pd.read_parquet("results/v21/lobo_cnn_sessions.parquet"); cpu = cpu[cpu.variant == "M0"].set_index("session_id")
    gate = lambda S_: 1 + S_.loc[pop, ["p_Ripe", "p_Overripe"]].values.argmax(1)
    cdr = {(v, sd): gate(R[(R.variant == v) & (R.seed == sd)].groupby("session_id")[CLS].mean()) for v in ["none"] + SETS for sd in seeds}
    cdr_cpu = gate(cpu); fus = {}
    for v in ["none"] + SETS:
        P6 = F3[F3.variant == v].assign(model="F3", split="lobo")
        fus[v] = {"F3": 1 + P6[P6.role == "endpoint"].set_index("session_id").loc[pop, ["p_Ripe", "p_Overripe"]].values.argmax(1), "R6": r5._anchored(P6, "F3", pop, bat)[0]}
    cells = [("all", "none", "all", "none", np.ones(len(pop), bool))]
    for s in SETS:
        inset = Q.loc[pop, f"q_{s}"].values
        cells += [("all", s, "without", "none", ~inset), ("without", s, "without", s, ~inset), ("without", s, "all", s, np.ones(len(pop), bool))]
    sc, con = [], []
    for tr, s, score, v, k in cells:
        for sd in seeds + ["cpu_shipped_42"]:
            if sd == "cpu_shipped_42" and v != "none": continue
            c = cdr_cpu if sd == "cpu_shipped_42" else cdr[(v, sd)]; plat = "cpu_shipped" if sd == "cpu_shipped_42" else "gpu"; sdn = 42 if sd == "cpu_shipped_42" else sd
            for b in ["pooled"] + B:
                kb = k & ((bat == b) if b != "pooled" else True)
                sc.append(dict(train=tr, session_set=s, score=score, platform=plat, seed=sdn, batch=b, arm="CDR_RO", **ev.endpoint_scores(y[kb], c[kb])))
            for cand in ["R6", "F3"]:
                r = ev.paired(y[k], c[k], fus[v][cand][k], fruit[k])
                con.append(dict(train=tr, session_set=s, score=score, platform=plat, seed=sdn, contrast=f"{cand} - CDR_RO", n_sessions=int(k.sum()),
                                **{f"{cand_}_macro_f1_RO": ev.endpoint_scores(y[k], p[k])["macro_f1_RO"] for cand_, p in [("CDR_RO", c), (cand, fus[v][cand])]}, **r))
    SC = pd.DataFrame(sc); CN = pd.DataFrame(con); summ = []; G = SC[SC.platform == "gpu"]
    for (tr, s, score, b), g in G.groupby(["train", "session_set", "score", "batch"], sort=False):
        x = g.set_index("seed").macro_f1_RO
        summ.append(dict(train=tr, session_set=s, score=score, statistic="CDR_RO_macro_f1_RO", batch=b, n=int(g.n.iloc[0]), n_seeds=len(x), seed42=x[42], seeds_mean=x.mean(),
                         seeds_sd=x.std(ddof=1), seeds_min=x.min(), seeds_max=x.max()))
    for (tr, s, score, c), g in CN[CN.platform == "gpu"].groupby(["train", "session_set", "score", "contrast"], sort=False):
        x = g.set_index("seed").d_f1_pp
        summ.append(dict(train=tr, session_set=s, score=score, statistic=c.replace(" - ", "_minus_") + "_pp", batch="pooled", n=int(g.n_sessions.iloc[0]), n_seeds=len(x), seed42=x[42],
                         seeds_mean=x.mean(), seeds_sd=x.std(ddof=1), seeds_min=x.min(), seeds_max=x.max(), seeds_positive=int((x > 0).sum()),
                         seeds_ci_excludes_zero=int(((g.ci_f1_lo_pp > 0) | (g.ci_f1_hi_pp < 0)).sum()), seeds_ci_lower_above_zero=int((g.ci_f1_lo_pp > 0).sum())))
    SM = pd.DataFrame(summ)
    # fall of CDR-RO when a set is removed from training: same seed, same scored sessions (trained on all minus trained without)
    fall = []; P = G[G.batch == "pooled"]; f1v = lambda tr, s, score: P[(P.train == tr) & (P.session_set == s) & (P.score == score)].set_index("seed").macro_f1_RO
    for s in SETS:
        for score in ["all", "without"]:
            a = f1v("all", "none", "all") if score == "all" else f1v("all", s, "without"); w = f1v("without", s, score); dlt = 100 * (a - w.loc[a.index])
            fall.append(dict(session_set=s, score=score, n=int(P[(P.train == "without") & (P.session_set == s) & (P.score == score)].n.iloc[0]), fall_pp_seed42=dlt[42],
                             fall_pp_mean=dlt.mean(), fall_pp_sd=dlt.std(ddof=1), fall_pp_min=dlt.min(), fall_pp_max=dlt.max(), seeds_with_fall=int((dlt > 0).sum()), n_seeds=len(dlt),
                             trained_all_mean=a.mean(), trained_all_sd=a.std(ddof=1), trained_all_min=a.min(), trained_all_max=a.max(), trained_without_mean=w.mean(),
                             trained_without_sd=w.std(ddof=1), trained_without_min=w.min(), trained_without_max=w.max(),
                             ranges_disjoint=bool(w.max() < a.min()), trained_without_seeds_below_trained_all_min=int((w < a.min()).sum()),
                             fall_mean_over_trained_all_sd=float(dlt.mean() / (100 * a.std(ddof=1))) if a.std(ddof=1) > 0 else np.nan))
    FL = pd.DataFrame(fall)
    # agreement of the gated CDR-RO predictions between fits of the unchanged network (104 endpoint sessions)
    fits = {"cpu_shipped_42": cdr_cpu, **{f"gpu_{sd}": cdr[("none", sd)] for sd in seeds}}; ag = []; names = list(fits)
    for i, a_ in enumerate(names):
        for b_ in names[i + 1:]:
            ag.append(dict(fit_a=a_, fit_b=b_, kind="cpu_vs_gpu" if "cpu" in a_ else "gpu_vs_gpu", predictions_differing_of_104=int((fits[a_] != fits[b_]).sum()),
                           differing_Immature=int(((fits[a_] != fits[b_]) & (bat == "Immature")).sum()), differing_Mature=int(((fits[a_] != fits[b_]) & (bat == "Mature")).sum()),
                           differing_Overmature=int(((fits[a_] != fits[b_]) & (bat == "Overmature")).sum())))
    AG = pd.DataFrame(ag)
    os.makedirs(TAB, exist_ok=True); AG.to_csv(f"{TAB}/lobo_seed_agreement.csv", index=False)
    SC.to_csv(f"{TAB}/lobo_seed_scores.csv", index=False); CN.to_csv(f"{TAB}/lobo_seed_contrasts.csv", index=False)
    SM.to_csv(f"{TAB}/lobo_seed_summary.csv", index=False); FL.to_csv(f"{TAB}/lobo_seed_fall.csv", index=False)
    print(SM[SM.batch == "pooled"].round(3).to_string(index=False)); print(FL.round(3).T.to_string()); print(AG.to_string(index=False))
    print(SC[(SC.train == "all") & (SC.session_set == "none")].pivot_table(index=["platform", "seed"], columns="batch", values="macro_f1_RO").round(3).to_string())


if __name__ == "__main__":
    {"partitions": partitions, "controls": controls, "lobo": lobo, "lobo_controls": lobo_controls, "lobo_seeds": lobo_seeds}[sys.argv[1]]()
