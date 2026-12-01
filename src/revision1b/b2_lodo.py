"""Revision 1b, B2 supporting analysis (a): leave-one-capture-date-out (LODO), fruit-grouped, and a within-date stratified
evaluation of the shipped Table-4 predictions.

LODO: for each of the 18 capture dates of the 268 sessions, the test set is the evaluation sessions of that date; the training
set excludes every fruit with any session on that date (fruit grouping kept), so the date itself is never seen in training.
  sensors   : the v1.3 development family of each sensor (thermal SVM-RBF, multispectral LR, RGB EfficientNet-B0 probe; same
              preprocessing and inner fruit-grouped grids, src/nested_selection/cands.py), refitted per held-out date on the
              captures of all sessions of the training fruits (as run_fits.py); sound: the knock CNN is not retrained (plan), so
              the classical sound family chosen most often by the nested family selection (results/v14/
              family_selection_frequency.csv: logreg) stands in for it (DEVIATIONS.md)
  metadata  : M-days (plan), M-order and T (date one-hot is all zeros for the unseen date) on the training sessions
Scores pooled over all held-out sessions; separately over dates with more than one class and dates with a single class
(accuracy only); per date. Fruit-cluster bootstrap (2000) of pooled macro-F1 and of sensor minus M-days.
Within-date stratified evaluation (no refit): for the shipped ten-partition outer-fold predictions of each Table-4 procedure
and the B1/B2 metadata controls, macro-F1 within each multi-class date (labels present on that date), averaged over those
dates weighted by their session count; ten-partition mean.
Outputs: results/revision1b/b2_lodo/{lodo_scores, lodo_per_date, lodo_contrasts, within_date_stratified, within_date_contrasts}.csv, lodo_predictions.parquet
usage (repo root): DURIAN_INTERMEDIATE=intermediate_common python src/revision1b/b2_lodo.py
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm, models as md
import cands  # noqa: E402

S = cm.sessions(); Sall = cm.sessions(all_sessions=True)
y = S.y.values.astype(int); fruit = S.fruit_id.values.astype(int); sid = np.asarray(S.session_id, dtype=str); n = len(S)
OUT = cm.out_dir("b2_lodo")
DATES = sorted(S.date.unique())
fam = pd.read_csv(os.path.join(cm.ROOT, "results", "v14", "family_selection_frequency.csv"))
snd = fam[(fam.modality == "sound") & (fam.candidate != "cnn")].sort_values("folds_selected", ascending=False, kind="stable").iloc[0].candidate
SENS = {"thermal": cands.SELECTED_V13["thermal"], "multispectral": cands.SELECTED_V13["multispectral"], "sound": snd, "rgb": cands.SELECTED_V13["rgb"]}
fr_on = Sall.groupby("date").fruit_id.apply(set)
META = S[["date", "days", "intake", "rank"]].reset_index(drop=True)

P = {}
for mod, cand in SENS.items():
    meta, X = cands.load(mod); msid = np.asarray(meta.session_id.astype(str), dtype=str); pr = np.full(n, -1)
    for d in DATES:
        excl = fr_on[d]; tr = np.where(~meta.fruit_id.isin(excl).values)[0]
        te_s = sid[S.date.values == d]; te = np.where(np.isin(msid, te_s))[0]
        q = cands.fit_predict(mod, cand, meta, X, tr, te)
        t = pd.DataFrame(q, columns=[0, 1, 2]); t["session_id"] = msid[te]; s = t.groupby("session_id")[[0, 1, 2]].mean()
        pr[np.isin(sid, s.index)] = s.reindex(sid[np.isin(sid, s.index)]).values.argmax(1)
    assert (pr >= 0).all(), mod
    P[f"{mod} ({cand})"] = pr; print(mod, cand, flush=True)
for name in ["M-days", "M-order", "T"]:
    pr = np.full(n, -1)
    for d in DATES:
        tr = ~S.fruit_id.isin(fr_on[d]).values; te = S.date.values == d
        est, _ = md.fit(name, META[tr], y[tr], fruit[tr]); pr[te] = est.predict(META[te])
    P[name] = pr

multi = S.groupby("date").y.nunique(); mdates = set(multi.index[multi > 1]); mm = S.date.isin(mdates).values
rows, prow = [], []
for m, pr in P.items():
    rows.append(dict(model=m, n=n, pooled_macro_f1=cm.mf1(y, pr), pooled_accuracy=accuracy_score(y, pr),
                     multi_class_dates_n=int(mm.sum()), multi_class_dates_macro_f1=cm.mf1(y[mm], pr[mm]), multi_class_dates_accuracy=accuracy_score(y[mm], pr[mm]),
                     single_class_dates_n=int((~mm).sum()), single_class_dates_accuracy=accuracy_score(y[~mm], pr[~mm])))
    for d in DATES:
        k = S.date.values == d
        prow.append(dict(model=m, date=d, n=int(k.sum()), classes=int(multi[d]), accuracy=accuracy_score(y[k], pr[k]),
                         macro_f1_labels_present=cm.mf1(y[k], pr[k], labels=sorted(set(y[k]))) if multi[d] > 1 else np.nan))
R = pd.DataFrame(rows)
# fruit-cluster bootstrap intervals of the pooled macro-F1 (all dates; multi-class dates)
rng_rows = []
cl = np.unique(fruit); idx = {c: np.flatnonzero(fruit == c) for c in cl}; rng = np.random.default_rng(cm.SEED)
B = [np.concatenate([idx[c] for c in rng.choice(cl, len(cl), replace=True)]) for _ in range(2000)]
for m, pr in P.items():
    v = [cm.mf1(y[s], pr[s]) for s in B]; R.loc[R.model == m, "pooled_macro_f1_ci_lo"] = np.percentile(v, 2.5); R.loc[R.model == m, "pooled_macro_f1_ci_hi"] = np.percentile(v, 97.5)
R.to_csv(f"{OUT}/lodo_scores.csv", index=False); pd.DataFrame(prow).to_csv(f"{OUT}/lodo_per_date.csv", index=False)
crow = []
for m in [k for k in P if not k.startswith(("M-", "T"))]:
    for ref in ["M-days", "T"]:
        for scope, k in [("all dates", np.ones(n, bool)), ("multi-class dates", mm)]:
            d = [cm.mf1(y[s][k[s]], P[m][s][k[s]]) - cm.mf1(y[s][k[s]], P[ref][s][k[s]]) for s in B]
            crow.append(dict(candidate=m, reference=ref, scope=scope, d_macro_f1_pp=100 * (cm.mf1(y[k], P[m][k]) - cm.mf1(y[k], P[ref][k])),
                             boot_ci_lo_pp=100 * np.percentile(d, 2.5), boot_ci_hi_pp=100 * np.percentile(d, 97.5)))
pd.DataFrame(crow).to_csv(f"{OUT}/lodo_contrasts.csv", index=False)
pd.DataFrame(dict(session_id=sid, date=S.date.values, y=y, **{m: pr for m, pr in P.items()})).to_parquet(f"{OUT}/lodo_predictions.parquet", index=False)

# ---------------------------------------------------------------- within-date stratified evaluation of shipped predictions
V = pd.read_parquet(os.path.join(cm.ROOT, "results", "v17", "matched_space_session_oof.parquet"))
EST = ["nestedfam_thermal", "nestedfam_multispectral", "nestedfam_sound", "nestedfam_rgb", "nestedfam_thermal+sound+rgb|mean",
       "nestedfam_thermal+multispectral+sound+rgb|stacking"]
B1 = pd.read_parquet(os.path.join(cm.OUT_ROOT, "b1_metadata", "oof_predictions.parquet")); B1 = B1[B1.task == "3class"]
B2 = pd.read_parquet(os.path.join(cm.OUT_ROOT, "b2_beyond_timing", "oof_predictions.parquet"))
w = S[mm].groupby("date").size()


DV = S.date.values


def strat(pr, idx=None):
    """session-weighted mean over multi-class dates of the within-date macro-F1 (labels present on the date); idx = resample"""
    idx = np.arange(n) if idx is None else idx
    yy, pp, dd = y[idx], pr[idx], DV[idx]; v, wt = [], []
    for d in w.index:
        k = dd == d
        if k.sum() == 0 or len(set(yy[k])) < 2: continue
        v.append(cm.mf1(yy[k], pp[k], labels=sorted(set(yy[k])))); wt.append(k.sum())
    return float(np.average(v, weights=wt))


PRS = {}
for p in cm.PARTS:
    for e in EST:
        g = V[(V.partition == ("p0cpu" if p == "p0" else p)) & (V.estimate == e)].set_index("session_id").loc[sid]
        PRS.setdefault(e.replace("nestedfam_", "S only: "), {})[p] = g[["p_Unripe", "p_Ripe", "p_Overripe"]].values.argmax(1)
    for m in ["M-date", "M-days", "M-order", "M-date+days", "T"]:
        PRS.setdefault(m, {})[p] = B1[(B1.model == m) & (B1.partition == p)].set_index("session_id").loc[sid].pred.values
    for m in ["T+thermal", "T+multispectral", "T+sound", "T+rgb", "T+thermal+sound+rgb|mean", "T+thermal+multispectral+sound+rgb|stacking"]:
        g = B2[(B2.model == m) & (B2.partition == p)].set_index("session_id").loc[sid]; PRS.setdefault(m, {})[p] = g[["p_Unripe", "p_Ripe", "p_Overripe"]].values.argmax(1)
SV = {m: {p: strat(d[p]) for p in cm.PARTS} for m, d in PRS.items()}
SRs = pd.DataFrame([dict(model=m, mean=np.mean(list(v.values())), min=min(v.values()), max=max(v.values()), primary=v["p0"]) for m, v in SV.items()])
SRs["n_dates"] = len(w); SRs["n_sessions"] = int(w.sum()); SRs.to_csv(f"{OUT}/within_date_stratified.csv", index=False)
# contrasts: ten-partition mean difference (partitions favouring) and primary-partition fruit-cluster bootstrap interval
PAIRS_ = [(f"T+{s}", "T") for s in ["thermal", "multispectral", "sound", "rgb", "thermal+sound+rgb|mean", "thermal+multispectral+sound+rgb|stacking"]] + \
         [(f"S only: {s}", r) for s in ["thermal", "multispectral", "sound", "rgb", "thermal+sound+rgb|mean", "thermal+multispectral+sound+rgb|stacking"] for r in ["M-days", "T"]]
wrow = []
for c_, r_ in PAIRS_:
    dpart = np.array([SV[c_][p] - SV[r_][p] for p in cm.PARTS])
    bd = [strat(PRS[c_]["p0"], s) - strat(PRS[r_]["p0"], s) for s in B]
    wrow.append(dict(candidate=c_, reference=r_, ten_mean_d_pp=100 * dpart.mean(), partitions_favouring_candidate=int((dpart > 0).sum()),
                     primary_d_pp=100 * dpart[0], primary_boot_ci_lo_pp=100 * np.percentile(bd, 2.5), primary_boot_ci_hi_pp=100 * np.percentile(bd, 97.5)))
pd.DataFrame(wrow).to_csv(f"{OUT}/within_date_contrasts.csv", index=False)
print(R.round(3).to_string()); print(SRs.round(3).to_string()); print(pd.DataFrame(wrow).round(1).to_string())
