"""Revision 1b, B2 supporting analysis (b): date probe (R5 M1 iii), the analogue of the batch probe of Section 4.7
(src/foundation/round5.py batch_decode: standardized balanced logistic regression, inner fruit-grouped GroupKFold(3) tuned on
balanced accuracy).

Units: the 268 evaluation sessions; features = the mean of each sensor's capture-level features over the session's captures
(thermal 67, multispectral 121, sound recording features 265, RGB hand-crafted 95, RGB EfficientNet-B0 embedding 1280; the
feature sets of src/nested_selection/cands.py). Outer folds: the ten fruit partitions (fruit-grouped).
Targets: (1) intake versus later session; (2) capture date (18 dates); (3) capture date among Unripe sessions only and (4) among
Ripe/Overripe sessions only (within-class probes: decodability of the date that does not pass through the class).
Reference 'label only': the same probe on the one-hot common label (how much of (1)-(2) the class alone explains).
Score: balanced accuracy (pooled per partition, mean and range over the ten partitions; corrected resampled interval of the
fold-level balanced accuracy); chance = 1 / number of classes of the target.
Outputs: results/revision1b/b2_date_probe/{date_probe, date_probe_per_fold}.csv
usage (repo root): DURIAN_INTERMEDIATE=intermediate_common python src/revision1b/b2_date_probe.py
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.metrics import balanced_accuracy_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm
import cands  # noqa: E402

S = cm.sessions(); sid = np.asarray(S.session_id, dtype=str); fruit = S.fruit_id.values.astype(int); n = len(S)
OUT = cm.out_dir("b2_date_probe")
FEAT = {}
for mod, keys in [("thermal", ["full"]), ("multispectral", ["full"]), ("sound", ["full"]), ("rgb", ["hc", "effnet"])]:
    meta, X = cands.load(mod)
    for k in keys:
        t = pd.DataFrame(X[k]); t["session_id"] = meta.session_id.astype(str).values
        FEAT[f"{mod}:{k}"] = t.groupby("session_id").mean().reindex(sid).values
FEAT["label only"] = np.eye(3)[S.y.values.astype(int)]
for k, v in FEAT.items(): assert not np.isnan(v).all(1).any(), k

INT = np.asarray(S.intake.astype(str), dtype=str); DAT = np.asarray(S.date.astype(str), dtype=str)
TARGETS = {"intake vs later": (INT, np.ones(n, bool)),
           "capture date": (DAT, np.ones(n, bool)),
           "capture date | Unripe": (DAT, S.y.values == 0),
           "capture date | Ripe or Overripe": (DAT, S.y.values > 0)}


def est(name):
    grid = [0.001, 0.01, 0.1] if name.endswith("effnet") else [0.01, 0.1, 1, 10]
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=5000, class_weight="balanced"))]), {"clf__C": grid}


# one BLAS/OpenMP thread for every fit: with several threads the 1280-dimensional RGB-embedding probes are not bit-reproducible
# between runs (a few fold-level predictions flip)
from threadpoolctl import threadpool_limits
_TP = threadpool_limits(1)
rows, pf = [], []
for tname, (t, m) in TARGETS.items():
    K = len(np.unique(t[m])); chance = 1.0 / K
    for fname, Xf in FEAT.items():
        if fname == "label only" and "|" in tname: continue          # the class is constant within these subsets
        part_ba, F50 = [], []
        for p in cm.PARTS:
            fo = cm.fold(S, p); pred = np.empty(n, object)
            for k in range(5):
                tr = m & (fo != k); te = m & (fo == k)
                e, g = est(fname)
                gs = GridSearchCV(e, g, cv=GroupKFold(3), scoring="balanced_accuracy", n_jobs=1).fit(Xf[tr], t[tr], groups=fruit[tr])
                pred[te] = gs.predict(Xf[te])
                F50.append(balanced_accuracy_score(t[te], pred[te].astype(str)))
                pf.append(dict(target=tname, features=fname, partition=p, fold=k, balanced_accuracy=F50[-1]))
            part_ba.append(balanced_accuracy_score(t[m], pred[m].astype(str)))
        mu, lo, hi, _ = cm.nb(np.array(F50) - chance)
        rows.append(dict(target=tname, features=fname, n_sessions=int(m.sum()), n_classes=K, chance=chance,
                         pooled_balanced_accuracy_mean=float(np.mean(part_ba)), pooled_balanced_accuracy_min=float(np.min(part_ba)),
                         pooled_balanced_accuracy_max=float(np.max(part_ba)), primary_pooled_balanced_accuracy=part_ba[0],
                         foldmean_balanced_accuracy=float(np.mean(F50)), foldmean_minus_chance=mu, minus_chance_ci_lo=lo, minus_chance_ci_hi=hi))
        print(tname, fname, round(np.mean(part_ba), 3), flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/date_probe.csv", index=False)
pd.DataFrame(pf).to_csv(f"{OUT}/date_probe_per_fold.csv", index=False)
