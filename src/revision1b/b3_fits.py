"""Revision 1b, B3 (R5 M1 iv) step 1: within-batch, fruit-grouped, two-class (Ripe vs Overripe) refits of every classical
candidate family of Table 4 on the endpoint sessions.

Population: endpoint sessions (results/v21/anchor_sessions.csv: not the intake anchor) of the 268 evaluation sessions with
common label Ripe or Overripe (106 sessions). For each partition p0..p9, batch b and candidate (src/nested_selection/cands.py,
same preprocessing and inner fruit-grouped grids), the training data are the captures of the population sessions of batch b in
the training folds; folds = the partition's fruit folds restricted to the batch. Outer fits (fold k held out) and fold-pair fits
(folds {a, b} held out, as run_fits.py) give the outer and inner out-of-fold predictions of the nested family selection.
A training set with one class gives that class probability 1; a fit that fails (e.g. too few samples for an inner grid value)
falls back to the training class proportions and is counted in the output.
Output: results/revision1b/b3_ripe_overripe/fits/<p>.parquet: session_id, batch, mod, cand, kind ('outer' or 'pair_ab'),
p_Overripe (session mean of capture probabilities), n_fallback.
usage (repo root): DURIAN_INTERMEDIATE=intermediate_common EMB_MOBILENET=intermediate_common/rgb/emb_mobilenetv2.npy \
       python src/revision1b/b3_fits.py [n_jobs]
Threads: every fit runs with one BLAS/OpenMP thread (threadpoolctl) so that results do not depend on the worker count.
"""
import os, sys, itertools, warnings
os.environ["CAND_NJ"] = "1"
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm
import cands  # noqa: E402
warnings.filterwarnings("ignore")

OUT = os.path.join(cm.out_dir("b3_ripe_overripe"), "fits"); os.makedirs(OUT, exist_ok=True)
PAIRS = list(itertools.combinations(range(5), 2))


def population(all_ro=False):
    S = cm.sessions()
    m = (S.y > 0) & (S.endpoint if not all_ro else True)
    return S[m].reset_index(drop=True)


def task(p, mod, cand, POP):
    with threadpool_limits(1):
        meta, X = cands.load(mod)
        ms = meta.session_id.astype(str)
        rows = []; nfb = 0
        for b in cm.BATCHES:
            P = POP[POP.batch == b]; sb = set(P.session_id)
            keep = np.where(ms.isin(sb).values)[0]
            fo_s = P.set_index("session_id")[f"fold_{p}"]; fo = ms.iloc[keep].map(fo_s).values.astype(int)
            yb = (P.set_index("session_id").y.loc[ms.iloc[keep]].values == 2).astype(int)      # 0 Ripe, 1 Overripe
            m2 = meta.iloc[keep].reset_index(drop=True).copy(); m2["y"] = yb
            X2 = {k: v[keep] for k, v in X.items()}
            splits = [("outer", [k]) for k in range(5)] + [(f"pair_{a}{c}", [a, c]) for a, c in PAIRS]
            for kind, held in splits:
                te = np.where(np.isin(fo, held))[0]; tr = np.where(~np.isin(fo, held))[0]
                if len(te) == 0: continue
                if len(tr) == 0 or len(np.unique(yb[tr])) < 2:
                    q = np.full(len(te), float(yb[tr].mean()) if len(tr) else 0.5); fb = int(len(tr) == 0)
                else:
                    try:
                        pp = cands.fit_predict(mod, cand, m2, X2, tr, te)
                        pp = pp[:, :2] / pp[:, :2].sum(1, keepdims=True)                 # PLSDA returns three columns
                        q = pp[:, 1]; fb = 0
                    except Exception:
                        q = np.full(len(te), float(yb[tr].mean())); fb = 1
                nfb += fb
                t = pd.DataFrame(dict(session_id=ms.iloc[keep].values[te], p_Overripe=q))
                s = t.groupby("session_id").p_Overripe.mean().reset_index()
                s["batch"] = b; s["mod"] = mod; s["cand"] = cand; s["kind"] = kind; s["n_fallback"] = fb; rows.append(s)
        return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    nj = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    parts = sys.argv[2].split(",") if len(sys.argv) > 2 else cm.PARTS
    POP = population(); assert len(POP) == 106, len(POP)
    jobs = [(p, mod, c) for p in parts for mod in ["thermal", "multispectral", "sound", "rgb"] for c in cands.CANDIDATES[mod] if c != "cnn"]
    res = Parallel(n_jobs=nj, verbose=5)(delayed(task)(p, mod, c, POP) for p, mod, c in jobs)
    for p in parts:
        D = pd.concat([r.assign(partition=j[0]) for r, j in zip(res, jobs) if j[0] == p], ignore_index=True)
        D.sort_values(["mod", "cand", "batch", "kind", "session_id"], kind="mergesort").reset_index(drop=True).to_parquet(f"{OUT}/{p}.parquet", index=False)
    print("written", OUT)
