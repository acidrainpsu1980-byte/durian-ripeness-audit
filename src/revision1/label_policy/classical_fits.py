"""RA3 (a, c): thermal SVM-RBF and RGB EfficientNet-B0 probe refitted without label-policy sessions (CPU, cached features).

  python src/revision1/label_policy/classical_fits.py partitions p0 [p1 ...]   none + the three sets, five outer folds of each partition
  python src/revision1/label_policy/classical_fits.py controls [set ...]        20 matched random-removal draws per set, partition p0
Estimators, inner searches and seeds: src/nested_selection/cands.py (unchanged). Training rows of outer fold k: captures of the
other four folds whose session is not in the removed set; every capture of fold k is predicted (so removed sessions are still scored).
Outputs (resumable, existing files are skipped): $LP_OUT/fits/<partition>/<set>/<modality>__<model>.npz and
$LP_OUT/fits_ctrl/<set>/d<NN>/<modality>__<model>.npz (arrays: files, outer = capture x 3 out-of-fold probabilities).
Control "none": must equal the shipped fits intermediate_v14/fits/<partition>/ exactly (asserted, max |diff| written to fits_identity.csv).
env: DURIAN_INTERMEDIATE=intermediate_common OMP_NUM_THREADS=4 (as run_all.sh).
"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp_common as lp
import cands


def fit(mod, cand, meta, X, fold, sid, removed, fn):
    if os.path.exists(fn): return None
    o = np.full((len(meta), 3), np.nan); rm = np.isin(sid, list(removed))
    for k in range(5):
        tr = np.flatnonzero((fold != k) & ~rm); te = np.flatnonzero(fold == k)
        o[te] = cands.fit_predict(mod, cand, meta, X, tr, te)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    np.savez_compressed(fn + ".tmp.npz", files=meta.file.values.astype(str), outer=o); os.replace(fn + ".tmp.npz", fn)
    return o


if __name__ == "__main__":
    Q = lp.question_sets(); PT = lp.partitions(); t0 = time.time(); cmd = sys.argv[1]
    data = {mod: cands.load(mod) for mod, _ in lp.MODELS}
    if cmd == "partitions":
        idf = f"{lp.OUT}/fits_identity.csv"
        for P in sys.argv[2:]:
            for mod, cand in lp.MODELS:
                meta, X = data[mod]; fold = meta.fruit_id.map(PT[P]).values.astype(int); sid = meta.session_id.astype(str).values
                for s in ["none"] + lp.SETS:
                    fn = f"{lp.OUT}/fits/{P}/{s}/{mod}__{cand}.npz"
                    o = fit(mod, cand, meta, X, fold, sid, lp.qset(Q, s), fn)
                    if o is not None and s == "none":
                        ref = np.load(f"intermediate_v14/fits/{P}/{mod}__{cand}.npz", allow_pickle=True)
                        assert (ref["files"].astype(str) == meta.file.values.astype(str)).all()
                        d = float(np.nanmax(np.abs(ref["outer"] - o))); assert d == 0.0, (P, mod, d)
                        with open(idf, "a") as f:
                            if f.tell() == 0: f.write("partition,modality,model,max_abs_diff_vs_shipped\n")
                            f.write(f"{P},{mod},{cand},{d}\n")
                    print(P, mod, cand, s, "skipped" if o is None else "done", f"{time.time()-t0:.0f}s", flush=True)
    elif cmd == "controls":
        D = lp.control_draws(Q); P = "p0"
        for s in (sys.argv[2:] or lp.SETS):
            for i in range(1, lp.N_DRAWS + 1):
                removed = set(D.session_id[(D.set == s) & (D.draw == i)])
                for mod, cand in lp.MODELS:
                    meta, X = data[mod]; fold = meta.fruit_id.map(PT[P]).values.astype(int); sid = meta.session_id.astype(str).values
                    o = fit(mod, cand, meta, X, fold, sid, removed, f"{lp.OUT}/fits_ctrl/{s}/d{i:02d}/{mod}__{cand}.npz")
                    print(s, i, mod, cand, "skipped" if o is None else "done", f"{time.time()-t0:.0f}s", flush=True)
    print("DONE", flush=True)
