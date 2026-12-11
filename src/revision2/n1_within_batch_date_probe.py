"""Revision 2, N1 (Reviewer 5, round 2): is the capture day decodable from sensor features within a maturity batch?
Plan: docs/ANALYSIS_PLAN_revision2.md (tag prereg-revision2), section N1.

Probe, features and folds as src/revision1b/b2_date_probe.py (standardized balanced logistic regression, inner fruit-grouped
GroupKFold(3) tuned on balanced accuracy; session-mean features; the ten fruit partitions restricted to the subset).
Subsets (Unripe evaluation sessions, one per fruit):
  N1-I  Immature, 5 vs 6 September          N1-M  Mature, 19 vs 20 September
  N1-O  Overmature, 24 September vs 2 October (descriptive only: the recorded harvest day differs between the two days)
Reported: pooled balanced accuracy per partition (mean, min, max), corrected resampled interval of the fold-level balanced
accuracy minus 0.5, permutation test on the primary partition (1,000 permutations of the capture day within the subset, whole
pipeline refitted; one-sided), Holm adjustment over the ten tests of N1-I and N1-M.
Outputs: results/revision2/n1_within_batch_date_probe/{within_batch_date_probe, per_fold, covariates}.csv
usage (repo root): DURIAN_INTERMEDIATE=intermediate_common python src/revision2/n1_within_batch_date_probe.py [n_jobs]
"""
import os, sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.metrics import balanced_accuracy_score
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "revision1b"))
import common as cm
import cands  # noqa: E402
warnings.filterwarnings("ignore")
NJ = int(sys.argv[1]) if len(sys.argv) > 1 else 8
NPERM = 1000
OUT = os.path.join(os.environ.get("REV2_OUT", os.path.join(cm.ROOT, "results", "revision2")), "n1_within_batch_date_probe"); os.makedirs(OUT, exist_ok=True)

S = cm.sessions(); sid = np.asarray(S.session_id, dtype=str); fruit = S.fruit_id.values.astype(int); n = len(S)
FEAT = {}
for mod, keys in [("thermal", ["full"]), ("multispectral", ["full"]), ("sound", ["full"]), ("rgb", ["hc", "effnet"])]:
    meta, X = cands.load(mod)
    for k in keys:
        t = pd.DataFrame(X[k]); t["session_id"] = meta.session_id.astype(str).values
        FEAT[f"{mod}:{k}"] = t.groupby("session_id").mean().reindex(sid).values
DAT = np.asarray(S.date.astype(str), dtype=str); U = S.y.values == 0; BT = S.batch.values
SUB = {"N1-I Immature, 5 vs 6 Sep": (U & (BT == "Immature") & np.isin(DAT, ["2025-09-05", "2025-09-06"]), "2025-09-06"),
       "N1-M Mature, 19 vs 20 Sep": (U & (BT == "Mature") & np.isin(DAT, ["2025-09-19", "2025-09-20"]), "2025-09-20"),
       "N1-O Overmature, 24 Sep vs 2 Oct (descriptive)": (U & (BT == "Overmature") & np.isin(DAT, ["2025-09-24", "2025-10-02"]), "2025-10-02")}
FOLDS = {p: cm.fold(S, p) for p in cm.PARTS}


def est(name):
    grid = [0.001, 0.01, 0.1] if name.endswith("effnet") else [0.01, 0.1, 1, 10]
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=5000, class_weight="balanced"))]), {"clf__C": grid}


def run(fname, m, t, parts):
    """t: 0/1 target on all n (used only where m). -> per-partition pooled BA, fold-level BA list"""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        Xf = FEAT[fname]; pooled, fl = [], []
        for p in parts:
            fo = FOLDS[p]; pred = np.full(n, -1)
            for k in range(5):
                tr = m & (fo != k); te = m & (fo == k)
                if te.sum() == 0: continue
                e, g = est(fname)
                gs = GridSearchCV(e, g, cv=GroupKFold(3), scoring="balanced_accuracy", n_jobs=1).fit(Xf[tr], t[tr], groups=fruit[tr])
                pred[te] = gs.predict(Xf[te]); fl.append((p, k, balanced_accuracy_score(t[te], pred[te])))
            pooled.append(balanced_accuracy_score(t[m], pred[m]))
    return pooled, fl


def one(fname, m, t, idx, pt):
    tt = t.copy(); tt[idx] = pt
    return run(fname, m, tt, ["p0"])[0][0]


if __name__ == "__main__":
    rows, pf = [], []
    for sname, (m, pos) in SUB.items():
        t = (DAT == pos).astype(int); idx = np.flatnonzero(m)
        rng = np.random.default_rng(cm.SEED)
        perms = [rng.permutation(t[idx]) for _ in range(NPERM)]
        for fname in FEAT:
            pooled, fl = run(fname, m, t, cm.PARTS)
            null = np.array(Parallel(n_jobs=NJ)(delayed(one)(fname, m, t, idx, pt) for pt in perms))
            pval = (1 + int((null >= pooled[0] - 1e-12).sum())) / (NPERM + 1)
            f50 = np.array([b for _, _, b in fl]); mu, lo, hi, _ = cm.nb(f50 - 0.5)
            rows.append(dict(subset=sname, features=fname, n_sessions=int(m.sum()), n_day1=int((t[m] == 0).sum()), n_day2=int((t[m] == 1).sum()),
                             pooled_balanced_accuracy_mean=float(np.mean(pooled)), pooled_balanced_accuracy_min=float(np.min(pooled)),
                             pooled_balanced_accuracy_max=float(np.max(pooled)), primary_pooled_balanced_accuracy=pooled[0],
                             foldmean_balanced_accuracy=float(f50.mean()), foldmean_minus_chance=mu, minus_chance_ci_lo=lo, minus_chance_ci_hi=hi,
                             perm_null_mean=float(null.mean()), perm_null_p95=float(np.percentile(null, 95)), perm_p_primary=pval, n_perm=NPERM))
            pf += [dict(subset=sname, features=fname, partition=p, fold=k, balanced_accuracy=b) for p, k, b in fl]
            print(sname, fname, round(np.mean(pooled), 3), pval, flush=True)
    R = pd.DataFrame(rows)
    # Holm adjustment over the ten tests of N1-I and N1-M
    k = (~R.subset.str.contains("descriptive")).values; pv = R.loc[k, "perm_p_primary"].values; o = np.argsort(pv, kind="stable")
    adj = np.empty(len(pv)); run_max = 0.0
    for r_, i in enumerate(o):
        run_max = max(run_max, min(1.0, (len(pv) - r_) * pv[i])); adj[i] = run_max
    R["perm_p_holm"] = np.nan; R.loc[k, "perm_p_holm"] = adj
    R["decodable_within_batch"] = (R.pooled_balanced_accuracy_mean > 0.5) & (R.minus_chance_ci_lo > 0) & (R.perm_p_holm < 0.05)
    R.to_csv(f"{OUT}/within_batch_date_probe.csv", index=False); pd.DataFrame(pf).to_csv(f"{OUT}/per_fold.csv", index=False)

    # descriptive covariates of the capture day within each subset
    man = pd.read_csv(os.path.join(os.environ.get("DURIAN_INTERMEDIATE", os.path.join(cm.ROOT, "intermediate_common")), "rgb", "rgb512_manifest.csv"))
    man["session_id"] = man.session_id.astype(str)
    cam = man.groupby("session_id").camera.agg(lambda v: "+".join(sorted(set(map(str, v))))).reindex(sid).values
    size = man.groupby("session_id")["Class"].first().reindex(sid).values if "Class" in man else np.full(n, "")
    crow = []
    for sname, (m, pos) in SUB.items():
        d = pd.DataFrame(dict(date=DAT[m], days_since_harvest=S.days.values[m], camera=cam[m], size_class=size[m]))
        for var in ["days_since_harvest", "camera", "size_class"]:
            for (dt, val), c in d.groupby(["date", var]).size().items():
                crow.append(dict(subset=sname, variable=var, date=dt, value=val, n_sessions=int(c)))
    pd.DataFrame(crow).to_csv(f"{OUT}/covariates.csv", index=False)
    print(R.round(3).to_string())
