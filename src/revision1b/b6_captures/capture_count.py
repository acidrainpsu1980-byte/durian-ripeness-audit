"""Revision 1b, B6(b): capture-count robustness (Reviewer 5, M4 / M7).

Session probabilities recomputed from k = 1 and k = 2 captures per session (20 random draws each; sessions with fewer captures
keep all) from the shipped capture-level outer-fold probabilities of the registered development pipelines (thermal svm_rbf,
multispectral logreg, sound knock CNN [knock -> recording mean; a sound capture = one recording], RGB EfficientNet-B0 probe), on
the registered ten-partition manifest (partition 0 = CPU knock CNN, intermediate_v14/cnn_cpu_p0; partitions 1-9 = GPU refits).
Designated fusions: thermal+sound+RGB mean rule (H1) and four-sensor nested stacking (H2). The stacker of each outer fold is the
registered one (fitted on the full-capture inner out-of-fold probabilities, nsel.fit_stacker) and is applied to the k-capture
outer session probabilities. The same draw (which captures) is used for all partitions and estimates; draw r of k uses
numpy default_rng([42, k, r]). DURIAN_P0_PLATFORM=gpu uses the GPU refit of partition 0 (B7a). k = 'all' reproduces results/v17/matched_space_session_oof.parquet (asserted).
usage (repo root): python src/revision1b/b6_captures/capture_count.py OUTDIR
writes OUTDIR/fold_scores.parquet (k, draw, partition, estimate, fold, macro_f1, accuracy), OUTDIR/captures_per_session.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common_b57 as common  # noqa: E402
import cands, nsel  # noqa: E402
from sklearn.metrics import f1_score, accuracy_score

MODS = ["thermal", "multispectral", "sound", "rgb"]; FIX = cands.SELECTED_V13
IV = os.path.join(common.ROOT, "intermediate_v14"); KN = f"{IV}/features_sound_knocks.parquet"
GPU = os.environ.get("DURIAN_P0_PLATFORM", "cpu") == "gpu"   # B7a: all-GPU manifest (partition 0 = GPU refit, intermediate_v14/cnn)
MANIFEST = [("p0", f"{IV}/cnn", "cnn_{P}_{kind}_{arg}.npy") if GPU else ("p0", f"{IV}/cnn_cpu_p0", "cnn_common_{kind}_{arg}.npy")] + \
           [(f"p{i}", f"{IV}/cnn", "cnn_{P}_{kind}_{arg}.npy") for i in range(1, 10)]
N_DRAWS = 20


def main(out):
    os.makedirs(out, exist_ok=True)
    E = common.sessions(); sid = E.session_id.values; y = E.y.values; fr = E.fruit_id.values
    recf = cands.load("sound")[0].file.values
    ref = pd.read_parquet(os.path.join(common.ROOT, "results", "v17", "matched_space_session_oof.parquet"))
    ref = ref[ref.partition.isin(["p0"] + [f"p{i}" for i in range(1, 10)])] if GPU else \
          ref[ref.partition.isin(["p0cpu"] + [f"p{i}" for i in range(1, 10)])].replace({"partition": {"p0cpu": "p0"}})
    meta = {m: cands.load(m)[0] for m in MODS}
    # capture index of every evaluation session per sensor
    cidx = {m: {s: np.flatnonzero(meta[m].session_id.astype(str).values == s) for s in sid} for m in MODS}
    pd.DataFrame([dict(sensor=m, captures_median=np.median([len(v) for v in cidx[m].values()]), captures_min=min(len(v) for v in cidx[m].values()),
                       captures_max=max(len(v) for v in cidx[m].values()), sessions_with_1=sum(len(v) == 1 for v in cidx[m].values()),
                       sessions_with_2=sum(len(v) == 2 for v in cidx[m].values()), sessions_with_3plus=sum(len(v) >= 3 for v in cidx[m].values()))
                  for m in MODS]).to_csv(f"{out}/captures_per_session.csv", index=False)
    # draws: chosen capture positions per (k, r, sensor, session)
    draws = {}
    for k in [1, 2]:
        for r in range(N_DRAWS):
            rng = np.random.default_rng([common.SEED, k, r])
            draws[(k, r)] = {m: {s: (v if len(v) <= k else np.sort(rng.choice(v, k, replace=False))) for s, v in ((s, cidx[m][s]) for s in sid)} for m in MODS}
    rows = []
    for P, cdir, cfmt in MANIFEST:
        pr = nsel.Preds(P, f"{IV}/fits", cdir, cfmt, KN, recf)
        outer = {m: pr._arrays(m, FIX[m])["outer"] for m in MODS}
        fold = E.fruit_id.map(nsel.PARTS[P]).values.astype(int)
        stk = []
        for k_ in range(5):   # registered stackers (four sensors), as nsel.evaluate
            tr = fold != k_
            Xtr = np.hstack([pr.inner(m, FIX[m], k_).reindex(sid[tr]).values for m in MODS]); assert not np.isnan(Xtr).any()
            stk.append(nsel.fit_stacker(Xtr, y[tr], fr[tr]))

        def estimates(sel):
            S = {m: np.vstack([np.nanmean(outer[m][sel[m][s]], 0) if sel is not None else np.nanmean(outer[m][cidx[m][s]], 0) for s in sid]) for m in MODS}
            est = {f"fixed_{m}": S[m] for m in MODS}
            est["fixed_thermal+sound+rgb|mean"] = nsel.combine([S["thermal"], S["sound"], S["rgb"]], "mean")
            st = np.zeros((len(sid), 3))
            for k_ in range(5): te = fold == k_; st[te] = stk[k_].predict_proba(np.hstack([S[m][te] for m in MODS]))
            est["fixed_thermal+multispectral+sound+rgb|stacking"] = st
            return est
        full = estimates(None)
        for e, a in full.items():   # k = all reproduces the shipped session probabilities
            g = ref[(ref.partition == P) & (ref.estimate == e)].set_index("session_id").loc[sid, common.CL].values
            assert np.abs(a - g).max() < 1e-9, (P, e, np.abs(a - g).max())
        for key, est in [(("all", 0), full)] + [((k, r), estimates(draws[(k, r)])) for k in [1, 2] for r in range(N_DRAWS)]:
            for e, a in est.items():
                pred = a.argmax(1)
                for k_ in range(5):
                    m_ = fold == k_
                    rows.append(dict(k=str(key[0]), draw=key[1], partition=P, estimate=e, fold=k_,
                                     macro_f1=f1_score(y[m_], pred[m_], average="macro"), accuracy=accuracy_score(y[m_], pred[m_])))
        print(P, "done", flush=True)
    pd.DataFrame(rows).to_parquet(f"{out}/fold_scores.parquet", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
