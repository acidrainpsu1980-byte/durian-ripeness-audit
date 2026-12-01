"""Revision 1b, B5(b): frozen pretrained embeddings + linear probe for every sensor with shipped embeddings (Reviewer 5, M4).

Probe (identical for every sensor; = the submitted RGB probe candidates cands._rgb('efficientnetb0_probe') and the round-5
'embedding_logreg' head): standardization + L2 logistic regression (class_weight balanced), C in {0.001, 0.01, 0.1}, chosen by
fruit-grouped 3-fold inner CV of the outer training captures (capture macro-F1); ten partitions x five outer folds; capture
probabilities averaged to the session.
Embeddings:
  RGB EfficientNet-B0 and MobileNetV2 (ImageNet; intermediate_common/rgb): the probe equals the submitted candidates, so their
      shipped outer-fold fits are used (intermediate_v14/fits/<P>/rgb__{efficientnetb0,mobilenetv2}_probe.npz);
  round-5 frozen embeddings (docs/round5/README_embeddings.md; kept on the GPU host, md5 checked against docs/round5/emb_md5_list.txt),
      primary encoder and feature of each modality: DINOv2-base pooler for thermal (padsq_fixed20to40C), multispectral (band8, the
      eight band embeddings concatenated, 6144) and RGB (padsq); BEATs (self-supervised) W150 maskedmean for sound, knock -> recording
      mean (emb/aggregated, one row per recording, = the 432 analysed recordings). Directory: R5_EMB.
Joined to the capture tables of the submitted pipelines (cands.load) by file name. BLAS single-threaded per worker.
usage (repo root): R5_EMB=<dir with the 4 embeddings + indexes> python src/revision1b/b5_representation/fit_probes.py OUTDIR [NJOBS]
writes OUTDIR/probe_session_oof.parquet and OUTDIR/probe_inner_choices.csv
"""
import os, sys, hashlib, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common_b57 as common  # noqa: E402
import cands  # noqa: E402
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold

EMB = os.environ.get("R5_EMB", "")
R5 = {"thermal": ("thermal_dinov2_padsq_fixed20to40C_pooler.npy", "thermal_dinov2_padsq_fixed20to40C_index.parquet", "dinov2"),
      "multispectral": ("multispectral_dinov2_band8_pooler.npy", "multispectral_dinov2_band8_index.parquet", "dinov2"),
      "rgb": ("rgb_dinov2_padsq_pooler.npy", "rgb_dinov2_padsq_index.parquet", "dinov2"),
      "sound": ("audio_beats_W150_maskedmean_recording.npy", "audio_beats_W150_recording_index.parquet", "beats")}


def r5_matrix(mod):
    npy, idx, _ = R5[mod]
    md5 = hashlib.md5(open(f"{EMB}/{npy}", "rb").read()).hexdigest()
    assert md5 in open(os.path.join(common.ROOT, "docs", "round5", "emb_md5_list.txt")).read(), (npy, md5)
    Z = np.load(f"{EMB}/{npy}").astype(np.float64); ix = pd.read_parquet(f"{EMB}/{idx}")
    key = ix["key"] if mod == "sound" else ix["file"]; assert key.is_unique and len(key) == len(Z)
    meta, _ = cands.load(mod); pos = pd.Series(range(len(key)), index=key.values).reindex(meta.file.values)
    assert pos.notna().all(), mod
    return meta, Z[pos.values.astype(int)].reshape(len(meta), -1)


def job(mod, P):
    warnings.filterwarnings("ignore")
    with threadpool_limits(1):
        meta, X = r5_matrix(mod); y = meta.y.values.astype(int); g = meta.fruit_id.values
        fold = meta.fruit_id.map(common.fruit_fold(P)).values.astype(int); o = np.full((len(meta), 3), np.nan); ch = []
        for k in range(5):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            gs = GridSearchCV(Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=common.SEED))]),
                              {"clf__C": [0.001, 0.01, 0.1]}, cv=GroupKFold(n_splits=3), scoring="f1_macro", n_jobs=1).fit(X[tr], y[tr], groups=g[tr])
            o[te] = gs.predict_proba(X[te]); ch.append(dict(modality=mod, partition=P, fold=k, C=gs.best_params_["clf__C"], inner_f1=gs.best_score_))
    return mod, P, o, meta.session_id.astype(str).values, ch


if __name__ == "__main__":
    out = sys.argv[1]; nj = int(sys.argv[2]) if len(sys.argv) > 2 else 8; os.makedirs(out, exist_ok=True)
    E = common.sessions(); sid = E.session_id.values; rows, chs = [], []

    def add(est, P, o, ssid):
        s = common.to_session(o, ssid, sid); assert not np.isnan(s).any(), (est, P)
        t = pd.DataFrame(s, columns=common.CL); t.insert(0, "y", E.y.values); t.insert(0, "outer_fold", E[f"fold_{P}"].values)
        t.insert(0, "fruit_id", E.fruit_id.values); t.insert(0, "session_id", sid); t.insert(0, "estimate", est); t.insert(0, "partition", P); rows.append(t)
    meta_rgb, _ = cands.load("rgb")
    for cand, est in [("efficientnetb0_probe", "probe_rgb_efficientnetb0"), ("mobilenetv2_probe", "probe_rgb_mobilenetv2")]:
        for P in common.PARTS:
            z = np.load(os.path.join(common.ROOT, "intermediate_v14", "fits", P, f"rgb__{cand}.npz"), allow_pickle=True)
            assert (z["files"] == meta_rgb.file.values.astype(str)).all(); add(est, P, z["outer"], meta_rgb.session_id.values)
    jobs = [(m, P) for m in ["multispectral", "thermal", "rgb", "sound"] for P in common.PARTS]
    with ProcessPoolExecutor(nj) as ex: res = list(ex.map(job, *zip(*jobs)))
    for mod, P, o, ssid, ch in res:
        add(f"probe_{mod}_{R5[mod][2]}", P, o, ssid); chs += ch
    pd.concat(rows, ignore_index=True).to_parquet(f"{out}/probe_session_oof.parquet", index=False)
    pd.DataFrame(chs).to_csv(f"{out}/probe_inner_choices.csv", index=False)
    print("written", out)
