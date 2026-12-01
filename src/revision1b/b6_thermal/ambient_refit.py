"""Revision 1b, B6(a), part 2: thermal procedure refitted on ambient-subtracted features, ten partitions (Reviewer 5, M4).

The deposit records no air temperature (durian_characteristics_cleaned.csv, the thermal metadata.csv and the JPG trailers carry
none; thermal_facts.py). The only ambient value available per session is the image-derived proxy the paper uses for Table 1:
the background median of each thermal frame (features_thermal.parquet: ambient_c = bg_median). Session ambient = mean of that
proxy over the session's thermal frames. Ambient-subtracted features: the 15 absolute-temperature features of the submitted
thermal feature set (fruit_mean, fruit_median, fruit_min, fruit_max, fruit_p5, fruit_p25, fruit_p75, fruit_p95, bg_mean, bg_median,
bg_p5, bg_p95, frame_min, frame_max, frame_mean; src/thermal/thermal_models.py abs_cols) minus the session ambient; the other 52
features are already relative to the frame background or geometric and are kept. All four thermal candidates (cands.py, same
code, grids and seeds) are refitted (5 outer + 10 fold-pair fits per partition, as run_fits.py), and the thermal procedure is
re-selected by nested family selection exactly as nsel.evaluate (pooled session macro-F1 of the inner predictions, ties: accuracy,
then candidate order). Reference arms from the same code on the unmodified features are the shipped fits (intermediate_v14/fits).
Addition (not in the plan, reported as such): 'ambient_only' = the submitted ambient-only ablation (logistic regression on the
frame background median; src/thermal/thermal_models.py) on the ten partitions, outer folds only.
usage (repo root): python src/revision1b/b6_thermal/ambient_refit.py OUTDIR [NJOBS]
writes OUTDIR/fits/<P>/thermal__<cand>.npz (as run_fits.py), OUTDIR/session_oof.parquet, OUTDIR/nested_choices.csv
"""
import os, sys, itertools, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common_b57 as common  # noqa: E402
import cands, nsel  # noqa: E402
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold

ABS = ["fruit_mean", "fruit_median", "fruit_min", "fruit_max", "fruit_p5", "fruit_p25", "fruit_p75", "fruit_p95",
       "bg_mean", "bg_median", "bg_p5", "bg_p95", "frame_min", "frame_max", "frame_mean"]
THC = cands.CANDIDATES["thermal"]


def thermal_columns():
    f = pd.read_parquet(f"{os.environ['DURIAN_INTERMEDIATE']}/features/features_thermal.parquet")
    meta = ["modality", "file", "zip_member", "fruit_id", "session_id", "orientation", "date_captured", "label_capture", "y",
            "actual", "Maturity_Stage", "Class", "fold_fruit", "fold_random"]
    excl = set(meta) | {"device", "ambient_c", "seg_fallback", "otsu_thr_c", "n_unique_vals"}
    return f, [c for c in f.columns if c not in excl]


def load_variant(variant):
    meta, X = cands.load("thermal"); f, cols = thermal_columns()
    assert np.array_equal(f[cols].values.astype(np.float64), X["full"]) and (f.file.values == meta.file.values).all()
    if variant == "ambient_sub":
        amb = f.groupby("session_id").ambient_c.transform("mean").values
        Z = f[cols].copy()
        for c in ABS: Z[c] = Z[c] - amb
        X = {"full": Z.values.astype(np.float64)}
    elif variant == "ambient_only":
        X = {"full": f[["bg_median"]].values.astype(np.float64)}
    return meta, X


def ambient_only_est():   # src/thermal/thermal_models.py ablation 'ambient_only' (logreg on bg_median)
    return cands._gs(Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=cands.SEED))]),
                     {"clf__C": [0.01, 0.1, 1, 10]})


def fit_job(variant, cand, P, out):
    warnings.filterwarnings("ignore")
    fn = f"{out}/fits/{P}/thermal__{cand}.npz"
    if os.path.exists(fn): return fn
    with threadpool_limits(4):     # the thread count of the shipped fits (run_all.sh, OMP_NUM_THREADS=4; CAND_NJ=2)
        meta, X = load_variant(variant); y = meta.y.values; g = meta.fruit_id.values
        fold = meta.fruit_id.map(common.fruit_fold(P)).values.astype(int)

        def fp(tr, te):
            if cand == "ambient_only":
                est = ambient_only_est(); est.fit(X["full"][tr], y[tr], groups=g[tr]); return est.predict_proba(X["full"][te])
            return cands.fit_predict("thermal", cand, meta, X, tr, te)
        res = {}; o = np.full((len(meta), 3), np.nan)
        for k in range(5):
            tr, te = np.where(fold != k)[0], np.where(fold == k)[0]; o[te] = fp(tr, te)
        res["outer"] = o
        if cand != "ambient_only":
            for a, b in itertools.combinations(range(5), 2):
                pp = np.full((len(meta), 3), np.nan)
                tr, te = np.where((fold != a) & (fold != b))[0], np.where((fold == a) | (fold == b))[0]; pp[te] = fp(tr, te)
                res[f"pair_{a}{b}"] = pp
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    np.savez_compressed(fn + ".tmp.npz", files=meta.file.values.astype(str), **res); os.replace(fn + ".tmp.npz", fn)
    return fn


def nested_thermal(fits_dir, P, E):
    """nested family selection for thermal only, as nsel.evaluate; returns session probabilities (aligned with E) and choices."""
    pr = nsel.Preds(P, fits_dir, None, None, os.path.join(common.ROOT, "intermediate_v14", "features_sound_knocks.parquet"), [])
    m = pr.capture_meta("thermal"); LAB = m.groupby(m.session_id.astype(str)).y.first()
    sid = E.session_id.values; fold = E.fruit_id.map(nsel.PARTS[P]).values.astype(int)
    O = {c: pr.session("thermal", c, "outer") for c in THC}; Pm = np.zeros((len(sid), 3)); ch = []
    for k in range(5):
        best = None
        for c in THC:
            s = pr.inner("thermal", c, k).dropna(); f1, acc = nsel.score(LAB.reindex(s.index).values.astype(int), s.values)
            if best is None or (f1, acc) > best[0]: best = ((f1, acc), c)
        ch.append(dict(partition=P, fold=k, chosen=best[1], inner_f1=best[0][0])); Pm[fold == k] = O[best[1]].reindex(sid[fold == k]).values
    return Pm, {c: O[c].reindex(sid).values for c in THC}, ch


if __name__ == "__main__":
    out = sys.argv[1]; nj = int(sys.argv[2]) if len(sys.argv) > 2 else 8; os.makedirs(out, exist_ok=True)
    jobs = [("ambient_sub", c, P) for c in ["svm_rbf", "rf", "lgbm", "logreg"] for P in common.PARTS]
    with ProcessPoolExecutor(nj) as ex: list(ex.map(fit_job, *zip(*jobs), [out] * len(jobs)))
    ao = f"{out}/ambient_only"
    with ProcessPoolExecutor(nj) as ex: list(ex.map(fit_job, ["ambient_only"] * 10, ["ambient_only"] * 10, common.PARTS, [ao] * 10))
    E = common.sessions(); rows, chs = [], []
    meta, _ = cands.load("thermal")
    for P in common.PARTS:
        arms = {}
        for tag, fd in [("original", os.path.join(common.ROOT, "intermediate_v14", "fits")), ("ambient_sub", f"{out}/fits")]:
            Pm, fixed, ch = nested_thermal(fd, P, E)
            arms[f"thermal_nestedfam_{tag}"] = Pm; arms[f"thermal_fixed_svm_rbf_{tag}"] = fixed["svm_rbf"]
            chs += [dict(r, features=tag) for r in ch]
        z = np.load(f"{ao}/fits/{P}/thermal__ambient_only.npz", allow_pickle=True)
        assert (z["files"] == meta.file.values.astype(str)).all()
        arms["thermal_ambient_proxy_only"] = common.to_session(z["outer"], meta.session_id.values, E.session_id.values)
        for e, a in arms.items():
            assert not np.isnan(a).any(), (P, e)
            t = pd.DataFrame(a, columns=common.CL)
            t.insert(0, "y", E.y.values); t.insert(0, "outer_fold", E[f"fold_{P}"].values); t.insert(0, "fruit_id", E.fruit_id.values)
            t.insert(0, "session_id", E.session_id.values); t.insert(0, "estimate", e); t.insert(0, "partition", P); rows.append(t)
    pd.concat(rows, ignore_index=True).to_parquet(f"{out}/session_oof.parquet", index=False)
    pd.DataFrame(chs).to_csv(f"{out}/nested_choices.csv", index=False)
    print("written", out)
