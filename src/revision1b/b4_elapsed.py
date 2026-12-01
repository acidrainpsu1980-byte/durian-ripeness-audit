"""Revision 1b, B4 (R5 M5): a properly tuned elapsed-time reference under leave-one-batch-out (LOBO).

Populations: (i) the 104 endpoint sessions of rounds 4-7 (the round-4 population: endpoint sessions of the fruits with a verified
intake recording; recovered from results/round4/classical_sessions.parquet and checked to be 104 evaluation endpoint sessions);
(ii) Reviewer 5's 109 sessions (all Ripe/Overripe sessions of the 268), reported separately.
Features: days = days_from_recorded_harvest; elapsed = days since the fruit's intake session (first session of the fruit in
audit/sessions.csv; on the 104 sessions this equals round 4's T1 feature, asserted).
Models, batch held out, tuned by fruit-grouped inner GroupKFold(3) within the two training batches (macro-F1):
  tree   DecisionTreeClassifier, max_depth in {1, 2, 3, 4}
  LR     standardized logistic regression, C in {0.01, 0.1, 1, 10, 100}
  tuned  learner (tree or LR) and its hyper-parameter both chosen by the inner CV (higher inner score; ties: tree)
unweighted (primary, as B1) and class_weight='balanced' (sensitivity); session level, gated (Ripe/Overripe only).
References: round 4's T1 (recomputed from results/round4/classical_sessions.parquet, 0.460) and the gated baseline CDR-RO
(results/v21/lobo_cnn_sessions.parquet, M0; 0.661); Reviewer 5's untuned depth-2 tree on days (reproduction).
Scores: macro-F1 over Ripe/Overripe pooled over the three held-out batches and per batch (src/anchor_physics/evaluate.py
endpoint_scores); difference to CDR-RO with the fruit-cluster bootstrap interval and fruit permutation p (evaluate.paired).
Outputs: results/revision1b/b4_elapsed/{scores, contrasts, chosen}.csv, predictions.parquet
usage (repo root): python src/revision1b/b4_elapsed.py
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GroupKFold, GridSearchCV
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm
sys.path.insert(0, os.path.join(cm.ROOT, "src", "anchor_physics")); sys.path.insert(0, os.path.join(cm.ROOT, "src"))
import evaluate as ev  # noqa: E402

OUT = cm.out_dir("b4_elapsed")
S = cm.sessions(); Sall = cm.sessions(all_sessions=True)
first = Sall[Sall.intake == 1].set_index("fruit_id").date_dt
S["elapsed"] = (S.date_dt - S.fruit_id.map(first)).dt.days.astype(float)
C4 = pd.read_parquet(os.path.join(cm.ROOT, "results", "round4", "classical_sessions.parquet"))
T1 = C4[(C4.model == "T1") & (C4.split == "lobo")].set_index("session_id")
POPS = {"104 (rounds 4-7)": sorted(set(T1.index) & set(S.session_id[S.endpoint & (S.y > 0)])),
        "109 (Reviewer 5: all Ripe/Overripe)": sorted(S.session_id[S.y > 0])}
assert len(POPS["104 (rounds 4-7)"]) == 104 and len(POPS["109 (Reviewer 5: all Ripe/Overripe)"]) == 109
LB = pd.read_parquet(os.path.join(cm.ROOT, "results", "v21", "lobo_cnn_sessions.parquet")); LB = LB[LB.variant == "M0"].set_index("session_id")
Si = S.set_index("session_id")
# round-4 T1 feature (elapsed days since the intake anchor, recording level) equals the session-level elapsed feature here
import round4 as r4  # noqa: E402
d4, _ = r4.recordings(); e4 = d4.groupby("session_id").elapsed_days.first()
assert (e4.reindex(POPS["104 (rounds 4-7)"]).values == Si.loc[POPS["104 (rounds 4-7)"], "elapsed"].values).all()


def learner(kind, cw):
    if kind == "tree":
        return DecisionTreeClassifier(random_state=cm.SEED, class_weight=cw), {"max_depth": [1, 2, 3, 4]}
    return Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=5000, class_weight=cw))]), {"clf__C": [0.01, 0.1, 1, 10, 100]}


def lobo(P, feat, kind, cw):
    X = P[[feat]].values.astype(float); yy = P.y.values; g = P.fruit_id.values; b = P.batch.values; pr = np.zeros(len(P), int); ch = []
    for hb in cm.BATCHES:
        tr, te = b != hb, b == hb
        if kind == "R5 depth-2 tree (untuned)":
            e = DecisionTreeClassifier(max_depth=2, random_state=cm.SEED, class_weight=cw).fit(X[tr], yy[tr]); pr[te] = e.predict(X[te]); continue
        fits = {}
        for k in (["tree", "LR"] if kind == "tuned" else [kind]):
            e, grid = learner(k, cw); fits[k] = GridSearchCV(e, grid, cv=GroupKFold(3), scoring="f1_macro", n_jobs=1).fit(X[tr], yy[tr], groups=g[tr])
        k = max(fits, key=lambda q: (fits[q].best_score_, q == "tree")); pr[te] = fits[k].predict(X[te])
        ch.append(dict(held_out=hb, learner=k, params=str(fits[k].best_params_), inner_macro_f1=fits[k].best_score_))
    return pr, ch


rows, crow, chosen, preds = [], [], [], []
for pop, ids in POPS.items():
    P = Si.loc[ids].reset_index(); yy = P.y.values.astype(int); fr = P.fruit_id.values.astype(int); bb = P.batch.values
    ref = {"CDR-RO (gated baseline)": 1 + LB.loc[ids, ["p_Ripe", "p_Overripe"]].values.argmax(1)}
    if pop.startswith("104"):
        ref["T1 (round 4, shipped)"] = 1 + T1.loc[ids, ["p_Ripe", "p_Overripe"]].values.argmax(1)
    M = dict(ref)
    for cw in [None, "balanced"]:
        for feat in ["days", "elapsed"]:
            for kind in ["tuned", "tree", "LR"] + (["R5 depth-2 tree (untuned)"] if cw is None else []):
                pr, ch = lobo(P, feat, kind, cw); name = f"{feat} | {kind}" + ("" if cw is None else " [balanced]"); M[name] = pr
                chosen += [dict(c, population=pop, model=name) for c in ch]
    for m, pr in M.items():
        rows.append(dict(population=pop, model=m, batch="pooled", **ev.endpoint_scores(yy, pr)))
        for b in cm.BATCHES:
            k = bb == b; rows.append(dict(population=pop, model=m, batch=b, **ev.endpoint_scores(yy[k], pr[k])))
        if m != "CDR-RO (gated baseline)":
            r = ev.paired(yy, M["CDR-RO (gated baseline)"], pr, fr); r.update(population=pop, candidate=m, reference="CDR-RO (gated baseline)"); crow.append(r)
        preds.append(pd.DataFrame(dict(population=pop, model=m, session_id=ids, batch=bb, y=yy, pred=pr)))
R = pd.DataFrame(rows)
t1 = R[(R.model == "T1 (round 4, shipped)") & (R.batch == "pooled")].macro_f1_RO.iloc[0]; cd = R[(R.model == "CDR-RO (gated baseline)") & (R.batch == "pooled") & R.population.str.startswith("104")].macro_f1_RO.iloc[0]
assert round(t1, 3) == 0.460 and round(cd, 3) == 0.661, (t1, cd)
R.to_csv(f"{OUT}/scores.csv", index=False); pd.DataFrame(crow).to_csv(f"{OUT}/contrasts.csv", index=False)
pd.DataFrame(chosen).to_csv(f"{OUT}/chosen.csv", index=False); pd.concat(preds, ignore_index=True).to_parquet(f"{OUT}/predictions.parquet", index=False)
w = R[R.batch == "pooled"].merge(pd.DataFrame(crow)[["population", "candidate", "d_f1_pp", "ci_f1_lo_pp", "ci_f1_hi_pp"]], left_on=["population", "model"], right_on=["population", "candidate"], how="left")
print(w[["population", "model", "macro_f1_RO", "d_f1_pp", "ci_f1_lo_pp", "ci_f1_hi_pp"]].round(3).to_string())
