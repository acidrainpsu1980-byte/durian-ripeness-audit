"""Revision 1b, B5(a): representation-matched sensor comparison (Reviewer 5, M4).

The same two learners for all four sensors, on the hand-crafted capture features of the submitted candidates (cands.load:
thermal 67, multispectral 121 ('full'), sound 265 recording features, RGB 95 hand-crafted ('hc')):
  lr   : median imputation + standardization + L2 logistic regression (class_weight balanced), C in {0.01, 0.1, 1, 10, 100}
  lgbm : median imputation + standardization + LightGBM, grid = the four LightGBM configurations of the submitted candidate
         space (cands._thermal('lgbm'), _ms('lightgbm'), _sound('lgbm'), _rgb('hc_lgbm'))
Hyper-parameters chosen by fruit-grouped 3-fold inner CV of the outer training captures (capture macro-F1, as the submitted
candidates); outer folds = the five folds of each of the ten partitions; capture probabilities averaged to the session.
BLAS and LightGBM are run single-threaded inside each worker so the result does not depend on OMP_NUM_THREADS.
usage (repo root): python src/revision1b/b5_representation/fit_matched.py OUTDIR [NJOBS]
writes OUTDIR/session_oof.parquet (partition, estimate, session_id, fruit_id, outer_fold, y, p_*) and OUTDIR/inner_choices.csv
"""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common_b57 as common  # noqa: E402
import cands  # noqa: E402
import lightgbm as lgb
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold

XS = {"thermal": "full", "multispectral": "full", "sound": "full", "rgb": "hc"}
C_GRID = [0.01, 0.1, 1, 10, 100]
_LG = dict(subsample_freq=1, class_weight="balanced", random_state=common.SEED, n_jobs=1, verbose=-1)
LGBM_GRID = [  # the four LightGBM configurations of the submitted candidate space (src/nested_selection/cands.py)
    dict(n_estimators=300, learning_rate=0.05, num_leaves=15, max_depth=-1, min_child_samples=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0),  # thermal lgbm
    dict(n_estimators=400, learning_rate=0.03, num_leaves=15, max_depth=-1, min_child_samples=20, subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0),  # multispectral lightgbm
    dict(n_estimators=400, learning_rate=0.03, num_leaves=15, max_depth=5, min_child_samples=10, subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0),  # sound lgbm
    dict(n_estimators=300, learning_rate=0.05, num_leaves=15, max_depth=-1, min_child_samples=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=0.0)]  # RGB hc_lgbm


def estimator(learner):
    pre = [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    if learner == "lr":
        pipe = Pipeline(pre + [("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=common.SEED))]); grid = {"clf__C": C_GRID}
    else:
        pipe = Pipeline(pre + [("clf", lgb.LGBMClassifier(**_LG, **LGBM_GRID[0]))]); grid = [{f"clf__{k}": [v] for k, v in g.items()} for g in LGBM_GRID]
    return GridSearchCV(pipe, grid, cv=GroupKFold(n_splits=3), scoring="f1_macro", n_jobs=1)


def job(mod, learner, P):
    warnings.filterwarnings("ignore")
    with threadpool_limits(1):
        meta, X = cands.load(mod); Xm = X[XS[mod]]; y = meta.y.values.astype(int); g = meta.fruit_id.values
        fold = meta.fruit_id.map(common.fruit_fold(P)).values.astype(int)
        o = np.full((len(meta), 3), np.nan); ch = []
        for k in range(5):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            gs = estimator(learner).fit(Xm[tr], y[tr], groups=g[tr]); assert list(gs.classes_) == [0, 1, 2]
            o[te] = gs.predict_proba(Xm[te])
            bp = gs.best_params_
            ch.append(dict(modality=mod, learner=learner, partition=P, fold=k, inner_f1=gs.best_score_,
                           choice=f"C={bp['clf__C']}" if learner == "lr" else f"config={[i for i, c in enumerate(LGBM_GRID) if all(bp[f'clf__{a}'] == v for a, v in c.items())][0]}"))
    return mod, learner, P, o, meta.session_id.astype(str).values, ch


if __name__ == "__main__":
    out = sys.argv[1]; nj = int(sys.argv[2]) if len(sys.argv) > 2 else 8; os.makedirs(out, exist_ok=True)
    E = common.sessions(); sid = E.session_id.values
    jobs = [(m, l, P) for l in ["lgbm", "lr"] for m in ["sound", "rgb", "multispectral", "thermal"] for P in common.PARTS]
    with ProcessPoolExecutor(nj) as ex: res = list(ex.map(job, *zip(*jobs)))
    rows, chs = [], []
    for mod, learner, P, o, ssid, ch in res:
        s = common.to_session(o, ssid, sid); assert not np.isnan(s).any(), (mod, P)
        t = pd.DataFrame(s, columns=common.CL); t.insert(0, "y", E.y.values); t.insert(0, "outer_fold", E[f"fold_{P}"].values)
        t.insert(0, "fruit_id", E.fruit_id.values); t.insert(0, "session_id", sid); t.insert(0, "estimate", f"hc_{learner}_{mod}"); t.insert(0, "partition", P)
        rows.append(t); chs += ch
    pd.concat(rows, ignore_index=True).to_parquet(f"{out}/session_oof.parquet", index=False)
    pd.DataFrame(chs).to_csv(f"{out}/inner_choices.csv", index=False)
    print("written", out)
