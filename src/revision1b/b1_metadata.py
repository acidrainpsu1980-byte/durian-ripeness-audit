"""Revision 1b, B1 (R5 M1 i, m9, m11): metadata-only negative controls on the 268 sessions and ten fruit partitions.

Three-class task: M-date, M-days, M-order, M-date+days (nested, plan grids), the timing model T of B2 (date + days + order,
logistic regression), majority class and uniform random (expectation over 2000 draws); unweighted fits (primary, as written in
the plan) and class_weight='balanced' (sensitivity); untuned reproductions of Reviewer 5's quick check.
Two-class task of Section 4.5 (Unripe vs Ripe+Overripe): M-order (m11) and the Table-4 procedures, scored as in
fusion_pipeline.metrics2 (P(Ripe)+P(Overripe) > 0.5).
Contrasts: each Table-4 procedure (results/v17/matched_space_session_oof.parquet; partition 0 = p0cpu) minus each control.
Outputs: results/revision1b/b1_metadata/{three_class_controls, two_class_controls, per_fold, chosen_hyperparameters,
procedure_minus_control}.csv, oof_predictions.parquet
usage (repo root): python src/revision1b/b1_metadata.py
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, accuracy_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm, models as md

S = cm.sessions(); y = S.y.values.astype(int); fruit = S.fruit_id.values.astype(int); n = len(S); assert n == 268
X = S[["date", "days", "intake", "rank"]].copy()
FOLDS = {p: cm.fold(S, p) for p in cm.PARTS}
OUT = cm.out_dir("b1_metadata")

NESTED = ["M-date", "M-days", "M-order", "M-date+days", "T"]
R5 = ["R5-date-LR(C=1)", "R5-days-tree(depth3)", "R5-date+days-tree(depth4)"]


def run(name, target, cw):
    preds, hp = {}, []
    for p in cm.PARTS:
        fo = FOLDS[p]; pr = np.zeros(n, int)
        for k in range(5):
            tr, te = fo != k, fo == k
            est, bp = md.fit(name, X[tr], target[tr], fruit[tr], cw)
            pr[te] = est.predict(X[te]); hp.append(dict(model=name, class_weight=str(cw), partition=p, fold=k, params=str(bp)))
        preds[p] = pr
    return preds, hp


rows, per_fold, HP, OOF = [], [], [], []
P3 = {}
for cw in [None, "balanced"]:
    for name in NESTED + (R5 if cw is None else []):
        preds, hp = run(name, y, cw); HP += hp
        key = name if cw is None else f"{name} [balanced]"; P3[key] = preds
        r = dict(task="3class", model=key, tuned=name not in R5, class_weight=str(cw)); r.update(cm.summarize(preds, y, FOLDS)); rows.append(r)
        for p in cm.PARTS:
            f, a = cm.fold_scores(y, preds[p], FOLDS[p])
            per_fold += [dict(task="3class", model=key, partition=p, fold=k, macro_f1=f[k], accuracy=a[k]) for k in range(5)]
            OOF.append(pd.DataFrame(dict(task="3class", model=key, partition=p, session_id=S.session_id, outer_fold=FOLDS[p], y=y, pred=preds[p])))
        print(key, round(rows[-1]["ten_foldmean_f1"], 3), flush=True)

# majority class (training-fold majority) and uniform random (expectation over 2000 draws per partition)
maj = {}
for p in cm.PARTS:
    fo = FOLDS[p]; pr = np.zeros(n, int)
    for k in range(5): pr[fo == k] = np.bincount(y[fo != k]).argmax()
    maj[p] = pr
P3["majority"] = maj
r = dict(task="3class", model="majority", tuned=False, class_weight="None"); r.update(cm.summarize(maj, y, FOLDS)); rows.append(r)
rng = np.random.default_rng(cm.SEED); uf, ua, upf = [], [], []
for p in cm.PARTS:
    fo = FOLDS[p]; ff, aa, pp = [], [], []
    for _ in range(2000):
        pr = rng.integers(0, 3, n); f, a = cm.fold_scores(y, pr, fo); ff.append(np.mean(f)); aa.append(np.mean(a)); pp.append(cm.mf1(y, pr))
    uf.append(np.mean(ff)); ua.append(np.mean(aa)); upf.append(np.mean(pp))
rows.append(dict(task="3class", model="uniform random (expectation, 2000 draws)", tuned=False, class_weight="None", ten_foldmean_f1=np.mean(uf),
                 ten_foldmean_acc=np.mean(ua), ten_pooled_f1=np.mean(upf), primary_foldmean_f1=uf[0], primary_foldmean_acc=ua[0], primary_pooled_f1=upf[0]))

# ---------------------------------------------------------------- two-class task (Section 4.5): Unripe vs Ripe+Overripe
y2 = (y > 0).astype(int); P2 = {}
for cw in [None, "balanced"]:
    for name in ["M-order", "M-date", "M-days", "M-date+days", "T"]:
        preds, hp = run(name, y2, cw); HP += [dict(h, task="2class") for h in hp]
        key = name if cw is None else f"{name} [balanced]"; P2[key] = preds
        r = dict(task="2class", model=key, tuned=True, class_weight=str(cw)); r.update(cm.summarize(preds, y2, FOLDS)); rows.append(r)
        for p in cm.PARTS:
            f, a = cm.fold_scores(y2, preds[p], FOLDS[p])
            per_fold += [dict(task="2class", model=key, partition=p, fold=k, macro_f1=f[k], accuracy=a[k]) for k in range(5)]
            OOF.append(pd.DataFrame(dict(task="2class", model=key, partition=p, session_id=S.session_id, outer_fold=FOLDS[p], y=y2, pred=preds[p])))
# intake flag used directly as the prediction (no fitting): later session -> Ripe/Overripe
P2["intake rule (later session = not Unripe)"] = {p: 1 - S.intake.values for p in cm.PARTS}
r = dict(task="2class", model="intake rule (later session = not Unripe)", tuned=False, class_weight="None")
r.update(cm.summarize(P2["intake rule (later session = not Unripe)"], y2, FOLDS)); rows.append(r)

# ---------------------------------------------------------------- Table-4 procedures (shipped OOF) and contrasts
V = pd.read_parquet(os.path.join(cm.ROOT, "results", "v17", "matched_space_session_oof.parquet"))
PROC = {"thermal (nested family)": "nestedfam_thermal", "multispectral (nested family)": "nestedfam_multispectral",
        "sound (nested family)": "nestedfam_sound", "RGB (nested family)": "nestedfam_rgb",
        "thermal+sound+RGB mean (nested families)": "nestedfam_thermal+sound+rgb|mean",
        "four-sensor stacking (nested families)": "nestedfam_thermal+multispectral+sound+rgb|stacking",
        "nested-selected configuration": "nested_cfg_nestedfam"}
SP3, SP2 = {}, {}
for lab, est in PROC.items():
    d3, d2 = {}, {}
    for p in cm.PARTS:
        g = V[(V.partition == ("p0cpu" if p == "p0" else p)) & (V.estimate == est)].set_index("session_id").loc[S.session_id]
        assert (g.y.values == y).all() and (g.outer_fold.values == FOLDS[p]).all()
        Pp = g[["p_Unripe", "p_Ripe", "p_Overripe"]].values; d3[p] = Pp.argmax(1); d2[p] = ((Pp[:, 1] + Pp[:, 2]) > 0.5).astype(int)
    SP3[lab], SP2[lab] = d3, d2
    for task, d, yy in [("3class", d3, y), ("2class", d2, y2)]:
        r = dict(task=task, model=f"[sensor] {lab}", tuned=True, class_weight="shipped"); r.update(cm.summarize(d, yy, FOLDS)); rows.append(r)
T = pd.DataFrame(rows)
T[T.task == "3class"].to_csv(f"{OUT}/three_class_controls.csv", index=False)
T[T.task == "2class"].to_csv(f"{OUT}/two_class_controls.csv", index=False)
pd.DataFrame(per_fold).to_csv(f"{OUT}/per_fold.csv", index=False)
pd.DataFrame(HP).to_csv(f"{OUT}/chosen_hyperparameters.csv", index=False)
pd.concat(OOF, ignore_index=True).to_parquet(f"{OUT}/oof_predictions.parquet", index=False)

crow = []
for task, SP, PM, yy in [("3class", SP3, P3, y), ("2class", SP2, P2, y2)]:
    refs = ["M-date", "M-days", "M-order", "M-date+days", "T"] if task == "3class" else ["M-order", "intake rule (later session = not Unripe)", "T"]
    for lab in SP:
        for ref in refs:
            r = dict(task=task, candidate=lab, reference=ref); r.update(cm.contrast(SP[lab], PM[ref], yy, FOLDS, fruit)); crow.append(r)
pd.DataFrame(crow).to_csv(f"{OUT}/procedure_minus_control.csv", index=False)
print("written", OUT)
