"""Revision 1, RA1: how many endpoint predictions change between the two anchor windows (W1 versus W0, same code, same platform).

Counts, per arm and held-out batch, the endpoint sessions whose predicted class differs between DIR/W0 and DIR/W1 (LOBO only, the split of
every primary contrast):
  round 1  knock-CNN variants of lobo_cnn_sessions.parquet (three-class argmax, 106 endpoint sessions)
  round 4  K1-K6 (current, baseline, concat, paired, change, shuffle; gated Ripe/Overripe argmax, 104 sessions)
  round 6  R6 (= anchored F3) and the anchored secondaries A1-anch, A5-anch, F1-anch (round5._anchored, 104 sessions)
  round 7  R7, R7-nc, R7-ce, R7-A, R7-noRGB (column `pred` of rta_sessions.parquet, endpoint rows, 104 sessions)
usage (repo root): python src/revision1/anchor_window/endpoint_prediction_changes.py [DIR]  -> DIR/endpoint_prediction_changes.csv
No model is fitted here.
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, "..", "..")
for p in [os.path.join(SRC, "anchor_physics"), os.path.join(SRC, "foundation"), SRC, os.path.join(SRC, "label_sensitivity"), os.path.join(SRC, "nested_selection")]:
    sys.path.insert(0, p)
import evaluate as ev, round4 as r4, round5 as r5
D = sys.argv[1] if len(sys.argv) > 1 else "results/revision1/anchor_window"
B = ev.BATCHES; PC = ev.PC; W = ["W0", "W1"]
ST = pd.read_csv("results/session_table.csv", low_memory=False); ST = ST[ST.n_modalities == 4].sort_values("session_id").set_index("session_id")
rows = []


def add(rnd, arm, sid, bat, y, p0, p1, n_expected):
    assert len(sid) == n_expected, (arm, len(sid))
    for b in B + ["all"]:
        k = (bat == b) if b != "all" else np.ones(len(sid), bool); ch = k & (p0 != p1)
        rows.append(dict(round=rnd, arm=arm, batch=b, endpoint_sessions=int(k.sum()), predictions_changed=int(ch.sum()),
                         changed_sessions=";".join(np.asarray(sid)[ch]), true_labels_of_changed=";".join(ev.CLASSES[i] for i in y[ch]) if hasattr(ev, "CLASSES") else
                         ";".join(["Unripe", "Ripe", "Overripe"][i] for i in y[ch]),
                         W0_correct_among_changed=int((p0[ch] == y[ch]).sum()), W1_correct_among_changed=int((p1[ch] == y[ch]).sum())))


# ---- round 1: 106 endpoint sessions (identical under W0 and W1, checked in endpoint_populations.csv)
import anchor_window as aw
A = {w: aw.read(f"{D}/{w}/v21/anchor_sessions.csv").set_index("session_id") for w in W}
ep = A["W0"].loc[ST.index, "endpoint"].values; assert (ep == A["W1"].loc[ST.index, "endpoint"].values).all()
sid1 = ST.index[ep]; y1 = ST.loc[sid1, "y"].values.astype(int); bat1 = ST.loc[sid1, "Maturity_Stage"].values
L = {w: pd.read_parquet(f"{D}/{w}/v21/lobo_cnn_sessions.parquet") for w in W}
for v in sorted(L["W0"].variant.unique()):
    p = {w: L[w][L[w].variant == v].set_index("session_id").loc[sid1, PC].values.argmax(1) for w in W}
    add(1, f"knock CNN {v}", sid1, bat1, y1, p["W0"], p["W1"], 106)

# ---- rounds 4, 6, 7: the 104-session population (round5.context under each window; asserted identical)
pops = {}
for w in W:
    r4.V21 = r5.V21 = f"{D}/{w}/v21"; pops[w] = list(r5.context()[3])
assert pops["W0"] == pops["W1"]; pop = pops["W0"]; y4 = ST.loc[pop, "y"].values.astype(int); bat4 = ST.loc[pop, "Maturity_Stage"].values
for h in ["current", "baseline", "concat", "paired", "change", "shuffle"]:
    p = {w: 1 + r4.knock_sessions([f"{D}/host_fits/{w}/round4/cnn/{h}/paired_lobo_{b}.npy" for b in B]).loc[pop, ["p_Ripe", "p_Overripe"]].values.argmax(1) for w in W}
    add(4, f"round-4 {h}", pop, bat4, y4, p["W0"], p["W1"], 104)
P6 = {w: pd.read_parquet(f"{D}/{w}/round6/probe_sessions_with_intake.parquet") for w in W}
P6 = {w: pd.concat([P6[w], r5._f1_rows(P6[w])], ignore_index=True) for w in W}
for m in r5.R6_SHIFTED:
    nm = "R6" if m == "F3" else f"{m}-anch"
    p = {w: r5._anchored(P6[w], m, pop, bat4)[0] for w in W}
    add(6, nm, pop, bat4, y4, p["W0"], p["W1"], 104)
R7 = {w: pd.read_parquet(f"{D}/{w}/round7/rta_sessions.parquet") for w in W}
for m in ["R7", "R7-nc", "R7-ce", "R7-A", "R7-noRGB"]:
    p = {}
    for w in W:
        g = R7[w][(R7[w].model == m) & (R7[w].split == "lobo") & (R7[w].role == "endpoint")].set_index("session_id")
        assert g.index.is_unique and set(pop) <= set(g.index), m; p[w] = g.loc[pop, "pred"].values.astype(int)
    add(7, m, pop, bat4, y4, p["W0"], p["W1"], 104)
R = pd.DataFrame(rows); R.to_csv(f"{D}/endpoint_prediction_changes.csv", index=False)
print(R[R.batch == "all"][["round", "arm", "endpoint_sessions", "predictions_changed", "true_labels_of_changed"]].to_string(index=False))
print(R[(R.batch != "all") & (R.predictions_changed > 0) & R["round"].isin([6, 7])][["round", "arm", "batch", "predictions_changed", "changed_sessions"]].to_string(index=False))
