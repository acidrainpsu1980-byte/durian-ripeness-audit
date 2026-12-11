"""Revision 2, N2 (Reviewer 5, round 2): does the within-date RGB gain over the timing model survive masking of the image
context?  Plan: docs/ANALYSIS_PLAN_revision2.md (tag prereg-revision2), section N2.

T and T+S as src/revision1b/b2_beyond_timing.py (models.spec("T"), models.spec("T+S"), unweighted). S = session class
log-probabilities of the EfficientNet-B0 linear probe (cands 'efficientnetb0_probe') fitted on four versions of the embedding:
  original (intermediate_common/rgb/emb_efficientnetb0.npy), fruit_only, fruit_body (stalk-free), context_only (intermediate_v15)
Leakage-free probabilities as src/nested_selection/run_fits.py: outer fold k from the fit on the other four folds; training
folds from the fold-pair fits excluding {k, j}. One BLAS thread per fit.
Primary outcome: within-date macro-F1 on the ten multi-class dates (as src/revision1b/b2_lodo.py, function strat),
D = T+S - T: ten-partition mean, partitions with D > 0, primary-partition fruit-cluster bootstrap interval (2,000, seed 42).
Secondary: pooled macro-F1 over the 268 sessions (common.contrast); accuracy on Ripe/Overripe sessions of the dates that hold
both classes.
Outputs: results/revision2/n2_within_date_rgb_masked/{within_date_contrasts, within_date_scores, pooled_contrasts,
ripe_overripe_accuracy, checks}.csv, oof_predictions.parquet
usage (repo root): DURIAN_INTERMEDIATE=intermediate_common python src/revision2/n2_within_date_rgb_masked.py [n_jobs]
"""
import os, sys, itertools, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "revision1b"))
import common as cm, models as md
import cands  # noqa: E402
warnings.filterwarnings("ignore")
NJ = int(sys.argv[1]) if len(sys.argv) > 1 else 8
OUT = os.path.join(os.environ.get("REV2_OUT", os.path.join(cm.ROOT, "results", "revision2")), "n2_within_date_rgb_masked"); os.makedirs(OUT, exist_ok=True)
I5 = os.path.join(cm.ROOT, "intermediate_v15"); IV = os.path.join(cm.ROOT, "intermediate_v14")
VARS = ["original", "fruit_only", "fruit_body", "context_only"]
CAND = "efficientnetb0_probe"

S = cm.sessions(); y = S.y.values.astype(int); fruit = S.fruit_id.values.astype(int); sid = np.asarray(S.session_id, dtype=str); n = len(S)
FOLDS = {p: cm.fold(S, p) for p in cm.PARTS}
PARTCSV = pd.read_csv(os.path.join(cm.ROOT, "src", "nested_selection", "partitions.csv")).set_index("fruit_id")


def emb(v, X):
    if v == "original": return X["effnet"]
    E = np.load(f"{I5}/emb_effb0_{v}.npy"); return E.mean(1) if E.ndim == 3 else E


def probs(v, p):
    """-> (outer n x 3, {k: inner n x 3 with NaN on fold k}, max abs difference to the shipped outer fit for 'original')"""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        meta, X = cands.load("rgb"); Xv = {"effnet": emb(v, X)}; assert len(Xv["effnet"]) == len(meta)
        cfold = meta.fruit_id.map(PARTCSV[p]).values.astype(int); msid = meta.session_id.astype(str).values

        def sess(arr):
            t = pd.DataFrame(arr, columns=[0, 1, 2]); t["session_id"] = msid
            return t.dropna().groupby("session_id")[[0, 1, 2]].mean()
        o = np.full((len(meta), 3), np.nan)
        for k in range(5):
            tr, te = np.where(cfold != k)[0], np.where(cfold == k)[0]
            o[te] = cands.fit_predict("rgb", CAND, meta, Xv, tr, te)
        diff = np.nan
        if v == "original":
            f = f"{IV}/fits/{p}/rgb__{CAND}.npz"
            if os.path.exists(f): diff = float(np.nanmax(np.abs(np.load(f)["outer"] - o)))
        outer = sess(o).reindex(sid).values
        pair = {}
        for a, b in itertools.combinations(range(5), 2):
            pp = np.full((len(meta), 3), np.nan)
            tr, te = np.where((cfold != a) & (cfold != b))[0], np.where((cfold == a) | (cfold == b))[0]
            pp[te] = cands.fit_predict("rgb", CAND, meta, Xv, tr, te); pair[(a, b)] = sess(pp).reindex(sid).values
        fo = FOLDS[p]; inner = {}
        for k in range(5):
            a_ = np.full((n, 3), np.nan)
            for j in range(5):
                if j == k: continue
                a_[fo == j] = pair[(min(k, j), max(k, j))][fo == j]
            inner[k] = a_
    return v, p, outer, inner, diff


if __name__ == "__main__":
    res = Parallel(n_jobs=NJ, verbose=5)(delayed(probs)(v, p) for v in VARS for p in cm.PARTS)
    PR = {(v, p): (o, i) for v, p, o, i, _ in res}
    chk = [dict(check="max abs difference of the 'original' outer capture probabilities to intermediate_v14/fits", partition=p, value=d)
           for v, p, _, _, d in res if v == "original"]
    META = S[["date", "days", "intake", "rank"]].reset_index(drop=True); SC = ["s_U", "s_R", "s_O"]
    LOG = lambda P: np.log(np.clip(P, 1e-6, 1.0))
    preds = {}; rows = []
    for p in cm.PARTS:
        fo = FOLDS[p]; pT = np.zeros(n, int)
        for k in range(5):
            tr, te = fo != k, fo == k
            est, _ = md.fit("T", META[tr], y[tr], fruit[tr]); pT[te] = est.predict(META[te])
        preds.setdefault("T", {})[p] = pT
        for v in VARS:
            outer, inner = PR[(v, p)]; pr_ = np.zeros(n, int)
            assert not np.isnan(outer).any()
            for k in range(5):
                tr, te = fo != k, fo == k
                assert not np.isnan(inner[k][tr]).any()
                Xtr = META[tr].copy(); Xtr[SC] = LOG(inner[k][tr]); Xte = META[te].copy(); Xte[SC] = LOG(outer[te])
                est, _ = md.fit("T+S", Xtr, y[tr], fruit[tr], extra=SC); pr_[te] = est.predict(Xte)
            preds.setdefault(f"T+rgb[{v}]", {})[p] = pr_; preds.setdefault(f"S only: rgb[{v}]", {})[p] = outer.argmax(1)
        print("partition", p, flush=True)
    # identity of T with the shipped revision-1b timing model
    B2 = pd.read_parquet(os.path.join(cm.ROOT, "results", "revision1b", "b2_beyond_timing", "oof_predictions.parquet"))
    for p in cm.PARTS:
        g = B2[(B2.model == "T") & (B2.partition == p)].set_index("session_id").loc[sid]
        same = int((g[["p_Unripe", "p_Ripe", "p_Overripe"]].values.argmax(1) == preds["T"][p]).sum())
        chk.append(dict(check="sessions with the same T prediction as results/revision1b/b2_beyond_timing", partition=p, value=same))
    pd.DataFrame(chk).to_csv(f"{OUT}/checks.csv", index=False)

    multi = S.groupby("date").y.nunique(); mdates = set(multi.index[multi > 1]); mm = S.date.isin(mdates).values
    w = S[mm].groupby("date").size(); DV = S.date.values

    def strat(pr, idx=None):
        idx = np.arange(n) if idx is None else idx
        yy, pp, dd = y[idx], pr[idx], DV[idx]; v_, wt = [], []
        for d in w.index:
            k = dd == d
            if k.sum() == 0 or len(set(yy[k])) < 2: continue
            v_.append(cm.mf1(yy[k], pp[k], labels=sorted(set(yy[k])))); wt.append(k.sum())
        return float(np.average(v_, weights=wt))

    cl = np.unique(fruit); idx = {c: np.flatnonzero(fruit == c) for c in cl}; rng = np.random.default_rng(cm.SEED)
    B = [np.concatenate([idx[c] for c in rng.choice(cl, len(cl), replace=True)]) for _ in range(2000)]
    SV = {m: {p: strat(d[p]) for p in cm.PARTS} for m, d in preds.items()}
    pd.DataFrame([dict(model=m, mean=np.mean(list(v.values())), min=min(v.values()), max=max(v.values()), primary=v["p0"],
                       n_dates=len(w), n_sessions=int(w.sum())) for m, v in SV.items()]).to_csv(f"{OUT}/within_date_scores.csv", index=False)
    wrow, prow_, arow = [], [], []
    ro_dates = [d for d in w.index if {1, 2} <= set(y[DV == d])]; ro = np.isin(DV, ro_dates) & (y > 0)
    for v in VARS:
        for c_, r_ in [(f"T+rgb[{v}]", "T"), (f"S only: rgb[{v}]", "T")]:
            dpart = np.array([SV[c_][p] - SV[r_][p] for p in cm.PARTS])
            bd = [strat(preds[c_]["p0"], s) - strat(preds[r_]["p0"], s) for s in B]
            lo, hi = np.percentile(bd, 2.5), np.percentile(bd, 97.5); fav = int((dpart > 0).sum())
            wrow.append(dict(candidate=c_, reference=r_, ten_mean_d_pp=100 * dpart.mean(), partitions_favouring_candidate=fav,
                             primary_d_pp=100 * dpart[0], primary_boot_ci_lo_pp=100 * lo, primary_boot_ci_hi_pp=100 * hi,
                             retains_gain=bool(fav >= 9 and lo > 0)))
            prow_.append(dict(candidate=c_, reference=r_, **cm.contrast(preds[c_], preds[r_], y, FOLDS, fruit)))
    for m in preds:
        a = [accuracy_score(y[ro], preds[m][p][ro]) for p in cm.PARTS]
        arow.append(dict(model=m, n_sessions=int(ro.sum()), n_dates=len(ro_dates), accuracy_mean=float(np.mean(a)), accuracy_min=min(a), accuracy_max=max(a)))
    W = pd.DataFrame(wrow); W.to_csv(f"{OUT}/within_date_contrasts.csv", index=False)
    pd.DataFrame(prow_).to_csv(f"{OUT}/pooled_contrasts.csv", index=False); pd.DataFrame(arow).to_csv(f"{OUT}/ripe_overripe_accuracy.csv", index=False)
    pd.concat([pd.DataFrame(dict(partition=p, model=m, session_id=sid, outer_fold=FOLDS[p], date=DV, y=y, pred=d[p])) for m, d in preds.items() for p in cm.PARTS]
              ).to_parquet(f"{OUT}/oof_predictions.parquet", index=False)
    print(W.round(2).to_string()); print(pd.DataFrame(arow).round(3).to_string()); print(pd.DataFrame(chk).to_string())
