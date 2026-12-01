"""Revision 1b, B3 (R5 M1 iv) step 2: Ripe vs Overripe on the endpoint sessions, within-batch fruit-grouped CV, ten partitions.

Inputs: results/revision1b/b3_ripe_overripe/fits/<p>.parquet (b3_fits.py: classical candidates, within-batch two-class refits);
the knock CNN (not retrained, plan): its two-class probability is P(Overripe) / (P(Ripe) + P(Overripe)) of the shipped
three-class fold-grouped fits of the same partition (outer fits for fold k, fold-pair fits for the inner predictions; partition 0
= registered CPU fits, 1-9 = GPU refits). These fits were trained on all batches and classes of the training folds, never on a
held-out fruit, so they are leakage-free but not within-batch (DEVIATIONS.md).
Procedures (two-class, decision p_Overripe > 0.5):
  <sensor> nested family : family chosen per outer fold k from the inner predictions (fold-pair fits {k, j}) of the training folds,
                           criterion pooled macro-F1 over the three batches (ties: accuracy, then candidate order), as nsel.py
  sound variants         : classical families only; knock CNN alone
  thermal+sound+RGB mean : mean of the three nested-family probabilities
  M-date, M-days         : metadata controls (models.py grids), fitted within each batch, inner fruit-grouped GroupKFold(3)
Scores: macro-F1 over Ripe/Overripe (primary) and accuracy; fold k pooled over the three batches; ten-partition fold-mean with the
corrected resampled interval; per batch (pooled within the batch, mean/min/max over partitions); contrasts sensor - M-days and
sensor - M-date (corrected resampled interval; primary-partition fruit-cluster bootstrap). Wording rule as B2.
Sensitivity: the metadata controls on all 109 Ripe/Overripe evaluation sessions (Reviewer 5's population).
Outputs: results/revision1b/b3_ripe_overripe/{scores, per_batch, contrasts, nested_family_choices, per_fold}.csv, oof_predictions.parquet
usage (repo root): DURIAN_INTERMEDIATE=intermediate_common python src/revision1b/b3_evaluate.py
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm, models as md
import cands, nsel  # noqa: E402

OUT = cm.out_dir("b3_ripe_overripe"); IV = os.path.join(cm.ROOT, "intermediate_v14")
S = cm.sessions()
MODS = ["thermal", "multispectral", "sound", "rgb"]; L = [0, 1]


def population(all_ro=False):
    m = (S.y > 0) & (S.endpoint if not all_ro else True)
    P = S[m].reset_index(drop=True).copy(); P["y2"] = (P.y == 2).astype(int); return P


POP = population(); assert len(POP) == 106
sid = np.asarray(POP.session_id, dtype=str); y = POP.y2.values; fruit = POP.fruit_id.values.astype(int); bat = POP.batch.values; n = len(POP)
FOLDS = {p: cm.fold(POP, p) for p in cm.PARTS}
recf = cands.load("sound")[0].file.values; KN = f"{IV}/features_sound_knocks.parquet"


def cnn_two_class(p):
    """{'outer': Series, 'pair_ab': Series} of p_Overripe for the population sessions (NaN where not predicted)"""
    cnn_dir, fmt = (f"{IV}/cnn_cpu_p0", "cnn_common_{kind}_{arg}.npy") if p == "p0" else (f"{IV}/cnn", "cnn_{P}_{kind}_{arg}.npy")
    pr = nsel.Preds(p, f"{IV}/fits", cnn_dir, fmt, KN, recf); out = {}
    for which in ["outer"] + [(a, b) for a in range(5) for b in range(a + 1, 5)]:
        s = pr.session("sound", "cnn", which).reindex(sid)
        out["outer" if which == "outer" else f"pair_{which[0]}{which[1]}"] = (s.p_Overripe / (s.p_Ripe + s.p_Overripe))
    return out


def arrays(p):
    """{(mod, cand): {kind: p_Overripe array over population (NaN where not predicted)}}"""
    D = pd.read_parquet(os.path.join(os.environ.get("B3_FITS", os.path.join(OUT, "fits")), f"{p}.parquet")); A = {}
    for (mod, cand, kind), g in D.groupby(["mod", "cand", "kind"], sort=False):
        A.setdefault((mod, cand), {})[kind] = g.set_index("session_id").p_Overripe.reindex(sid).values
    c = cnn_two_class(p); A[("sound", "cnn")] = {k: v.values for k, v in c.items()}
    return A, int(D.n_fallback.sum())


def pk(a, b): return f"pair_{min(a, b)}{max(a, b)}"


def nested(A, fo, mod, cands_):
    """nested family choice per outer fold; returns outer p_Overripe, inner arrays per fold, choices"""
    out = np.full(n, np.nan); inner = {}; ch = []
    for k in range(5):
        best = None
        for c in cands_:
            q = np.full(n, np.nan)
            for j in range(5):
                if j != k: q[fo == j] = A[(mod, c)][pk(k, j)][fo == j]
            m = fo != k; assert not np.isnan(q[m]).any(), (mod, c, k)
            pr = (q[m] > 0.5).astype(int); sc = (cm.mf1(y[m], pr, L), accuracy_score(y[m], pr))
            if best is None or sc > best[0]: best = (sc, c, q)
        out[fo == k] = A[(mod, best[1])]["outer"][fo == k]; inner[k] = best[2]; ch.append(dict(modality=mod, fold=k, family=best[1], inner_f1=best[0][0]))
    assert not np.isnan(out).any()
    return out, inner, ch


def metadata(P, name, fo, target, fr):
    pr = np.zeros(len(P), int); X = P[["date", "days", "intake", "rank"]].reset_index(drop=True)
    for b in cm.BATCHES:
        for k in range(5):
            te = (P.batch.values == b) & (fo == k); tr = (P.batch.values == b) & (fo != k)
            if not te.any(): continue
            est, _ = md.fit(name, X[tr], target[tr], fr[tr]); pr[te] = est.predict(X[te])
    return pr


PRED, PROB, CH, NFB = {}, [], [], 0
for p in cm.PARTS:
    A, nfb = arrays(p); NFB += nfb; fo = FOLDS[p]; NP = {}
    for mod in MODS:
        cl = [c for c in cands.CANDIDATES[mod]]
        NP[mod], _, ch = nested(A, fo, mod, cl); CH += [dict(c, partition=p, procedure=f"{mod} (nested family)") for c in ch]
    NP["sound (classical families only)"], _, ch = nested(A, fo, "sound", [c for c in cands.CANDIDATES["sound"] if c != "cnn"])
    CH += [dict(c, partition=p, procedure="sound (classical families only)") for c in ch]
    NP["sound (knock CNN only, three-class fits)"] = A[("sound", "cnn")]["outer"]
    NP["thermal+sound+RGB mean (nested families)"] = np.mean([NP["thermal"], NP["sound"], NP["rgb"]], 0)
    for k_, v in NP.items():
        lab = k_ if "(" in k_ else f"{k_} (nested family)"
        PRED.setdefault(lab, {})[p] = (v > 0.5).astype(int)
        PROB.append(pd.DataFrame(dict(partition=p, model=lab, session_id=sid, batch=bat, outer_fold=fo, y=y, p_Overripe=v)))
    for name in ["M-date", "M-days"]:
        pr = metadata(POP, name, fo, y, fruit); PRED.setdefault(name, {})[p] = pr
        PROB.append(pd.DataFrame(dict(partition=p, model=name, session_id=sid, batch=bat, outer_fold=fo, y=y, p_Overripe=pr.astype(float))))
    print("partition", p, flush=True)

rows, brow, pf = [], [], []
for m, d in PRED.items():
    r = dict(population="endpoint Ripe/Overripe (106)", model=m); r.update(cm.summarize(d, y, FOLDS, labels=L)); rows.append(r)
    for b in cm.BATCHES:
        k = bat == b; v = [cm.mf1(y[k], d[p][k], L) for p in cm.PARTS]; a = [accuracy_score(y[k], d[p][k]) for p in cm.PARTS]
        brow.append(dict(model=m, batch=b, n=int(k.sum()), n_overripe=int(y[k].sum()), pooled_macro_f1_mean=np.mean(v), pooled_macro_f1_min=np.min(v),
                         pooled_macro_f1_max=np.max(v), pooled_accuracy_mean=np.mean(a), primary_pooled_macro_f1=v[0]))
    for p in cm.PARTS:
        f, a = cm.fold_scores(y, d[p], FOLDS[p], L); pf += [dict(model=m, partition=p, fold=k, macro_f1=f[k], accuracy=a[k]) for k in range(5)]
# sensitivity population: all 109 Ripe/Overripe sessions (metadata controls only)
P9 = population(all_ro=True); y9 = P9.y2.values; F9 = {p: cm.fold(P9, p) for p in cm.PARTS}; fr9 = P9.fruit_id.values.astype(int)
for name in ["M-date", "M-days"]:
    d = {p: metadata(P9, name, F9[p], y9, fr9) for p in cm.PARTS}
    r = dict(population="all Ripe/Overripe (109)", model=name); r.update(cm.summarize(d, y9, F9, labels=L)); rows.append(r)
crow = []
for m in [k for k in PRED if not k.startswith("M-")]:
    for ref in ["M-days", "M-date"]:
        r = dict(candidate=m, reference=ref); r.update(cm.contrast(PRED[m], PRED[ref], y, FOLDS, fruit, labels=L)); r["wording_rule"] = cm.wording(r["d_f1_ci_lo_pp"]); crow.append(r)
pd.DataFrame(rows).to_csv(f"{OUT}/scores.csv", index=False)
pd.DataFrame(brow).to_csv(f"{OUT}/per_batch.csv", index=False)
pd.DataFrame(crow).to_csv(f"{OUT}/contrasts.csv", index=False)
pd.DataFrame(CH).to_csv(f"{OUT}/nested_family_choices.csv", index=False)
pd.DataFrame(pf).to_csv(f"{OUT}/per_fold.csv", index=False)
pd.concat(PROB, ignore_index=True).to_parquet(f"{OUT}/oof_predictions.parquet", index=False)
print("fallback fits:", NFB)
print(pd.DataFrame(rows)[["population", "model", "ten_foldmean_f1", "ten_f1_ci_lo", "ten_f1_ci_hi", "ten_pooled_f1", "primary_pooled_f1"]].round(3).to_string())
print(pd.DataFrame(crow)[["candidate", "reference", "d_f1_pp", "d_f1_ci_lo_pp", "d_f1_ci_hi_pp", "wording_rule"]].round(1).to_string())
