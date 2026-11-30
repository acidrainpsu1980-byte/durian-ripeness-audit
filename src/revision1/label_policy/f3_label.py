"""RA3 (b): F3 (round-5 four-sensor embedding fusion; R6 = F3 with the round-6 intake-anchored logit shift) refitted without
label-policy sessions, leave-one-batch-out.

  python src/revision1/label_policy/f3_label.py OUT [controls]   (needs the frozen round-5 embeddings: R5_EMB; GPU host, CPU only)
"controls" (addition to the plan, see DEVIATIONS.md): also the 20 matched random-removal draws per set of lp_common.control_draws()
-> OUT/f3_ctrl_sessions.parquet, OUT/f3_ctrl_fit_log.csv (variant = ctrl_<set>_dNN).
Same units, blocks, standardisation, estimator, grid and inner CV as round5.fit6()/probe_blocks(..., intake_rows=True); the only change:
endpoint sessions of the removed set are dropped from the TRAINING rows of the two training batches. The endpoint sessions of the
held-out batch (all of them, removed or not) and the label-free intake sessions of every batch are predicted, so that both scoring
populations and the registered anchored shift (anchor set unchanged, W0) can be evaluated.
Writes OUT/f3_sessions.parquet (variant, session_id, role, held_out, batch, p_Ripe, p_Overripe), OUT/f3_fit_log.csv (training rows,
removed training rows, chosen C per variant x held-out batch) and OUT/f3_identity.json: the 'none' variant must reproduce the F3 LOBO
rows of results/round6/probe_sessions_with_intake.parquet (max |diff| < 1e-9, asserted).
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, GridSearchCV
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "foundation"))
import lp_common as lp
import round5 as r5
lc = r5.lc; B = r5.B


def units():
    d, T, A, pop, lab, fb, ff = r5.context(); SESS = {}
    Z = r5.audio_recordings("A1", d); SESS["A1"] = pd.DataFrame(Z).groupby(d.session_id.values).mean()
    for mod in ["thermal", "ms", "rgb"]:
        X, u = r5.image_embeddings(mod, "DINO", d, T, A, lab); SESS[mod] = pd.DataFrame(X).groupby(u.session_id.values).mean()
    S = sorted(set.intersection(*[set(v.index) for v in SESS.values()]))
    su = pd.DataFrame({"session_id": S}); su["fruit_id"] = su.session_id.str.split("_").str[0].astype(int)
    su["batch"] = su.fruit_id.map(fb); su["label"] = su.session_id.map(lab); su["intake"] = su.session_id.map(A.anchor).fillna(False).astype(bool)
    su["has_base"] = su.fruit_id.isin(set(d.fruit_id[d.intake]))
    return su, [SESS[k].loc[S].values for k in ["A1", "thermal", "ms", "rgb"]], pop


def probe_blocks_removed(blocks, su, removed, variant):
    rows, log = [], []; ep = (~su.intake & su.has_base).values; rm = su.session_id.isin(removed).values
    y = su.label.map({"Ripe": 1, "Overripe": 2}); trainable = ep & y.notna().values; y = y.fillna(0).astype(int).values
    for b in B:
        trm = su.batch.values != b; tem = su.batch.values == b
        tr = trainable & trm & ~rm; te = (ep & tem) | su.intake.values; Xs = []
        for Bk in blocks:
            mu = Bk[tr].mean(0); sd = Bk[tr].std(0) + 1e-8; Xs.append((Bk - mu) / sd / np.sqrt(Bk.shape[1]))
        X = np.hstack(Xs); est, grid = lc.estimator("embedding_logreg")
        gs = GridSearchCV(est, grid, cv=GroupKFold(3), scoring="f1_macro", n_jobs=1).fit(X[tr], y[tr], groups=su.fruit_id.values[tr])
        q = gs.predict_proba(X[te]); assert list(gs.classes_) == [1, 2]
        t = pd.DataFrame({"variant": variant, "session_id": su.session_id.values[te], "role": r5._roles(su, te, tem), "held_out": b,
                          "batch": su.batch.values[te], "p_Ripe": q[:, 0], "p_Overripe": q[:, 1]})
        rows.append(t)
        log.append(dict(variant=variant, held_out=b, n_train=int(tr.sum()), n_train_removed=int((trainable & trm & rm).sum()),
                        n_train_ripe=int((y[tr] == 1).sum()), n_train_overripe=int((y[tr] == 2).sum()), C=gs.best_params_["clf__C"],
                        n_endpoint_test=int((ep & tem).sum()), n_endpoint_test_in_set=int((ep & tem & rm).sum())))
    return rows, log


if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); Q = lp.question_sets()
    su, blocks, pop = units(); rows, log = [], []
    for v in ["none"] + lp.SETS:
        r, l = probe_blocks_removed(blocks, su, lp.qset(Q, v), v); rows += r; log += l
    P = pd.concat(rows, ignore_index=True)
    ref = pd.read_parquet("results/round6/probe_sessions_with_intake.parquet"); ref = ref[(ref.model == "F3") & (ref.split == "lobo")]
    k = ["session_id", "role", "held_out"]; a = P[P.variant == "none"].set_index(k)[["p_Ripe", "p_Overripe"]]; b = ref.set_index(k)[["p_Ripe", "p_Overripe"]]
    assert len(a) == len(b) and set(a.index) == set(b.index); dmax = float(np.abs(a.loc[b.index].values - b.values).max()); assert dmax < 1e-9, dmax
    P.to_parquet(f"{out}/f3_sessions.parquet", index=False); pd.DataFrame(log).to_csv(f"{out}/f3_fit_log.csv", index=False)
    import sklearn
    json.dump({"none_vs_round6_F3_lobo_max_abs_diff": dmax, "rows_compared": int(len(b)), "sklearn": sklearn.__version__, "numpy": np.__version__,
               "pandas": pd.__version__}, open(f"{out}/f3_identity.json", "w"), indent=1)
    print("f3 written", len(P), "rows; identity max|diff|", f"{dmax:.1e}"); print(pd.DataFrame(log).to_string(index=False))
    if len(sys.argv) > 2 and sys.argv[2] == "controls":
        D = lp.control_draws(Q); rows, log = [], []
        for s_ in lp.SETS:
            for i in range(1, lp.N_DRAWS + 1):
                r, l = probe_blocks_removed(blocks, su, set(D.session_id[(D.set == s_) & (D.draw == i)]), f"ctrl_{s_}_d{i:02d}"); rows += r; log += l
        pd.concat(rows, ignore_index=True).to_parquet(f"{out}/f3_ctrl_sessions.parquet", index=False)
        pd.DataFrame(log).to_csv(f"{out}/f3_ctrl_fit_log.csv", index=False); print("f3 controls written", len(log), "fits")
