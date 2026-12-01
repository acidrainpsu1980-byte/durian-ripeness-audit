"""Revision 1b, B2 (R5 M1 ii): does a sensor add information beyond acquisition timing?  Nested T vs T+S, ten partitions.

T   = logistic regression on date (one-hot) + days + order (intake, rank)            [models.spec("T")]
T+S = T plus the sensor procedure's session class log-probabilities (3 columns)       [models.spec("T+S")]
C tuned by fruit-grouped inner folds (GroupKFold(3)); unweighted (primary, as B1) and class_weight='balanced' (sensitivity).

Sensor probabilities, leakage-free (no session's probability comes from a model that saw its label):
  outer test fold k : the shipped outer-fold session probabilities of the procedure (asserted equal to
                      results/v17/matched_space_session_oof.parquet)
  training folds j  : INNER out-of-fold probabilities of the shipped nested pipeline (src/nested_selection/nsel.py): for
                      fold j != k the probabilities of the fold-pair fit that excluded folds {k, j} (intermediate_v14/fits,
                      intermediate_v14/cnn, intermediate_v14/cnn_cpu_p0), family = the nested family chosen for outer fold k.
  Single sensors and the thermal+sound+RGB mean rule use these directly (mean rule = mean of the three inner probabilities).
  Four-sensor stacking: the stacker itself has no shipped inner OOF output; for fold j it is refitted (nsel.fit_stacker, same
  grid) on the inner probabilities of the three folds other than {k, j} and applied to fold j's inner probabilities
  (closest leakage-free alternative; see results/revision1b/DEVIATIONS.md). No model (and no knock CNN) is retrained.
Partitions: p0 with the registered CPU knock CNN (p0cpu), p1-p9 with the GPU refits (as Table 4).
Outputs: results/revision1b/b2_beyond_timing/{contrasts, scores, per_fold}.csv, oof_predictions.parquet
usage (repo root): DURIAN_INTERMEDIATE=intermediate_common python src/revision1b/b2_beyond_timing.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm, models as md
import cands, nsel   # noqa: E402  (src/nested_selection on sys.path via common)

S = cm.sessions(); y = S.y.values.astype(int); fruit = S.fruit_id.values.astype(int); sid = np.asarray(S.session_id, dtype=str); n = len(S)
FOLDS = {p: cm.fold(S, p) for p in cm.PARTS}
OUT = cm.out_dir("b2_beyond_timing")
IV = os.path.join(cm.ROOT, "intermediate_v14"); MODS = nsel.MODS
V = pd.read_parquet(os.path.join(cm.ROOT, "results", "v17", "matched_space_session_oof.parquet"))
recf = cands.load("sound")[0].file.values; KN = f"{IV}/features_sound_knocks.parquet"
PROCS = ["thermal", "multispectral", "sound", "rgb", "thermal+sound+rgb|mean", "thermal+multispectral+sound+rgb|stacking"]
SHIP = {m: f"nestedfam_{m}" for m in PROCS}
LOG = lambda P: np.log(np.clip(P, 1e-6, 1.0))


def sensor_probs(p):
    """-> {proc: (outer (n x 3), {k: inner (n x 3) with NaN on fold k})}"""
    cnn_dir, fmt = (f"{IV}/cnn_cpu_p0", "cnn_common_{kind}_{arg}.npy") if p == "p0" else (f"{IV}/cnn", "cnn_{P}_{kind}_{arg}.npy")
    pr = nsel.Preds(p, f"{IV}/fits", cnn_dir, fmt, KN, recf); fo = FOLDS[p]
    O, I, LAB = {}, {}, {}
    for mod in MODS:
        m = pr.capture_meta(mod); LAB[mod] = m.groupby(m.session_id.astype(str)).y.first()
        for c in cands.CANDIDATES[mod]:
            O[(mod, c)] = pr.session(mod, c, "outer")
            for k in range(5): I[(mod, c, k)] = pr.inner(mod, c, k)
    chosen = {}
    for mod in MODS:                                       # nested family choice exactly as nsel.evaluate
        for k in range(5):
            best = None
            for c in cands.CANDIDATES[mod]:
                s = I[(mod, c, k)].dropna(); sc = nsel.score(LAB[mod].reindex(s.index).values.astype(int), s.values)
                if best is None or sc > best[0]: best = (sc, c)
            chosen[(mod, k)] = best[1]
    res = {}
    for mod in MODS:
        out = np.zeros((n, 3)); inn = {}
        for k in range(5):
            out[fo == k] = O[(mod, chosen[(mod, k)])].reindex(sid[fo == k]).values
            a = I[(mod, chosen[(mod, k)], k)].reindex(sid).values.copy(); a[fo == k] = np.nan; inn[k] = a
        res[mod] = (out, inn)
    tsr = ("thermal", "sound", "rgb")
    res["thermal+sound+rgb|mean"] = (np.mean([res[m][0] for m in tsr], 0), {k: np.mean([res[m][1][k] for m in tsr], 0) for k in range(5)})
    # four-sensor nested stacking: outer as matched_space.py; inner by refitting the stacker without fold j
    out = np.zeros((n, 3)); inn = {}
    for k in range(5):
        tr, te = fo != k, fo == k
        Xk = np.hstack([res[m][1][k] for m in MODS])                    # inner probabilities (NaN on fold k)
        gs = nsel.fit_stacker(Xk[tr], y[tr], fruit[tr]); out[te] = gs.predict_proba(np.hstack([res[m][0][te] for m in MODS]))
        a = np.full((n, 3), np.nan)
        for j in range(5):
            if j == k: continue
            trj = tr & (fo != j); tej = fo == j
            gj = nsel.fit_stacker(Xk[trj], y[trj], fruit[trj]); a[tej] = gj.predict_proba(Xk[tej])
        inn[k] = a
    res["thermal+multispectral+sound+rgb|stacking"] = (out, inn)
    # identity with the shipped Table-4 outer-fold probabilities
    for proc in PROCS:
        g = V[(V.partition == ("p0cpu" if p == "p0" else p)) & (V.estimate == SHIP[proc])].set_index("session_id").loc[sid]
        assert np.allclose(g[["p_Unripe", "p_Ripe", "p_Overripe"]].values, res[proc][0], atol=1e-9), (p, proc)
        for k in range(5): assert not np.isnan(res[proc][1][k][fo != k]).any(), (p, proc, k)
    return res, chosen


META = S[["date", "days", "intake", "rank"]].reset_index(drop=True)
SC = ["s_U", "s_R", "s_O"]
preds = {}; probs = []; choice_rows = []
for p in cm.PARTS:
    res, chosen = sensor_probs(p); fo = FOLDS[p]
    choice_rows += [dict(partition=p, modality=m, fold=k, family=c) for (m, k), c in chosen.items()]
    for cw in [None, "balanced"]:
        tag = "" if cw is None else " [balanced]"
        pT = np.zeros(n, int); PT = np.zeros((n, 3))
        for k in range(5):
            tr, te = fo != k, fo == k
            est, _ = md.fit("T", META[tr], y[tr], fruit[tr], cw); pT[te] = est.predict(META[te]); PT[te] = md.proba(est, META[te], [0, 1, 2])
        preds.setdefault("T" + tag, {})[p] = pT
        probs.append(pd.DataFrame(dict(partition=p, model="T" + tag, session_id=sid, outer_fold=fo, y=y, p_Unripe=PT[:, 0], p_Ripe=PT[:, 1], p_Overripe=PT[:, 2])))
        for proc in PROCS:
            outer, inner = res[proc]; pr_ = np.zeros(n, int); PP = np.zeros((n, 3))
            for k in range(5):
                tr, te = fo != k, fo == k
                Xtr = META[tr].copy(); Xtr[SC] = LOG(inner[k][tr]); Xte = META[te].copy(); Xte[SC] = LOG(outer[te])
                est, _ = md.fit("T+S", Xtr, y[tr], fruit[tr], cw, extra=SC); pr_[te] = est.predict(Xte); PP[te] = md.proba(est, Xte, [0, 1, 2])
            preds.setdefault(f"T+{proc}{tag}", {})[p] = pr_
            if cw is None: preds.setdefault(f"S only: {proc}", {})[p] = outer.argmax(1)
            probs.append(pd.DataFrame(dict(partition=p, model=f"T+{proc}{tag}", session_id=sid, outer_fold=fo, y=y, p_Unripe=PP[:, 0], p_Ripe=PP[:, 1], p_Overripe=PP[:, 2])))
    print("partition", p, flush=True)

rows, crow, pf = [], [], []
for m, d in preds.items():
    r = dict(model=m); r.update(cm.summarize(d, y, FOLDS)); rows.append(r)
    for p in cm.PARTS:
        f, a = cm.fold_scores(y, d[p], FOLDS[p]); pf += [dict(model=m, partition=p, fold=k, macro_f1=f[k], accuracy=a[k]) for k in range(5)]
for cw_tag in ["", " [balanced]"]:
    for proc in PROCS:
        r = dict(procedure=proc, class_weight="balanced" if cw_tag else "None", candidate=f"T+{proc}{cw_tag}", reference=f"T{cw_tag}")
        r.update(cm.contrast(preds[f"T+{proc}{cw_tag}"], preds[f"T{cw_tag}"], y, FOLDS, fruit))
        r["wording_rule"] = cm.wording(r["d_f1_ci_lo_pp"]); crow.append(r)
pd.DataFrame(rows).to_csv(f"{OUT}/scores.csv", index=False)
pd.DataFrame(crow).to_csv(f"{OUT}/contrasts.csv", index=False)
pd.DataFrame(pf).to_csv(f"{OUT}/per_fold.csv", index=False)
pd.DataFrame(choice_rows).to_csv(f"{OUT}/nested_family_choices.csv", index=False)
pd.concat(probs, ignore_index=True).to_parquet(f"{OUT}/oof_predictions.parquet", index=False)
print(pd.DataFrame(crow)[["candidate", "d_f1_pp", "d_f1_ci_lo_pp", "d_f1_ci_hi_pp", "primary_boot_d_f1_lo_pp", "primary_boot_d_f1_hi_pp", "wording_rule"]].round(2).to_string())
