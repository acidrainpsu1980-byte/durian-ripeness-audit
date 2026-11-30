"""Revision 1, RA1, exploratory addition (not in the plan): how much do the primary contrasts that rest on a retrained knock CNN
move when only the training seed changes, compared with the move between the two anchor windows?

Fits (host_seed_control.sh; GPU, same code and settings as host_fit.sh): round-1 M1 and round-4 K1 (current) and K4 (paired), LOBO,
seeds 43-46 under W0 and W1; seed 42 is the main run (DIR/host_fits). The references M0 / CDR-RO are the shipped networks.
Per window and seed: pooled endpoint macro-F1 (Ripe/Overripe) of M1 (106 sessions), K1 and K4 (104 sessions) and the contrasts
PA1 = M1 - M0, P1 = K4 - K1, P2 = K4 - CDR-RO, computed with the functions of the round scripts. No interval is computed here.
usage (repo root): python src/revision1/anchor_window/seed_control.py [DIR]   -> DIR/seed_control.csv, DIR/seed_control_summary.csv
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, "..", "..")
for p in [os.path.join(SRC, "anchor_physics"), os.path.join(SRC, "foundation"), SRC, os.path.join(SRC, "label_sensitivity"), os.path.join(SRC, "nested_selection")]:
    sys.path.insert(0, p)
import anchor_window as aw, evaluate as ev, round4 as r4, round5 as r5
D = sys.argv[1] if len(sys.argv) > 1 else "results/revision1/anchor_window"
B = ev.BATCHES; PC = ev.PC; SEEDS = [42, 43, 44, 45, 46]
ST = pd.read_csv("results/session_table.csv", low_memory=False); ST = ST[ST.n_modalities == 4].sort_values("session_id").set_index("session_id")
kn = pd.read_parquet("intermediate_v14/features_sound_knocks.parquet")[["file"]]
excl = set(open("data/sound_exclude_wrong_session.txt").read().split()); keep = ~kn.file.isin(excl).values
man = pd.read_csv("data/sound_recording_manifest.csv").set_index("file")


def m1_sessions(d):                                   # as cnn_adapt.to_sessions: recording mean over verified knocks, session mean over recordings
    P = np.full((len(kn), 3), np.nan, np.float32)
    for b in B:
        Q = np.load(f"{d}/cnn_common_lobo_{b}.npy"); m = np.isfinite(Q).all(1); assert not np.isfinite(P[m]).any(); P[m] = Q[m]
    k = pd.DataFrame(P, columns=PC); k["file"] = kn.file.values; k = k[keep & np.isfinite(P).all(1)]
    r = k.groupby("file")[PC].mean(); r["session_id"] = r.index.map(man.session_id); return r.groupby("session_id")[PC].mean()


rows = []
for w in ["W0", "W1"]:
    A = aw.read(f"{D}/{w}/v21/anchor_sessions.csv").set_index("session_id"); ep = A.loc[ST.index, "endpoint"].values
    y = ST.y.values.astype(int); L = pd.read_parquet(f"{D}/{w}/v21/lobo_cnn_sessions.parquet")
    M0 = L[L.variant == "M0"].set_index("session_id").loc[ST.index, PC].values.argmax(1)
    r4.V21 = r5.V21 = f"{D}/{w}/v21"; pop = list(r5.context()[3]); y4 = ST.loc[pop, "y"].values.astype(int)
    cdr = 1 + L[L.variant == "M0"].set_index("session_id").loc[pop, ["p_Ripe", "p_Overripe"]].values.argmax(1)
    f = lambda yy, pp: ev.endpoint_scores(yy, pp)["macro_f1_RO"]
    for s in SEEDS:
        if s == 42: dm, dk = f"{D}/host_fits/{w}/v21/cnn/M1", f"{D}/host_fits/{w}/round4/cnn"
        else: dm, dk = f"{D}/seed_fits/{w}/seed{s}/M1", f"{D}/seed_fits/{w}/seed{s}"
        S1 = m1_sessions(dm).loc[ST.index, PC].values
        if s == 42:                                   # control: the main run's M1 session probabilities
            ref = L[L.variant == "M1"].set_index("session_id").loc[ST.index, PC].values; assert np.abs(S1 - ref).max() < 1e-6
        m1 = S1.argmax(1)
        K = {h: 1 + r4.knock_sessions([f"{dk}/{h}/paired_lobo_{b}.npy" for b in B]).loc[pop, ["p_Ripe", "p_Overripe"]].values.argmax(1) for h in ["current", "paired"]}
        rows.append(dict(window=w, seed=s, f1_M0=f(y[ep], M0[ep]), f1_M1=f(y[ep], m1[ep]), f1_CDR_RO=f(y4, cdr), f1_K1=f(y4, K["current"]), f1_K4=f(y4, K["paired"]),
                         PA1_pp=100 * (f(y[ep], m1[ep]) - f(y[ep], M0[ep])), P1_pp=100 * (f(y4, K["paired"]) - f(y4, K["current"])),
                         P2_pp=100 * (f(y4, K["paired"]) - f(y4, cdr))))
R = pd.DataFrame(rows); R.to_csv(f"{D}/seed_control.csv", index=False)
# control: seed 42 reproduces the main tables
PRT = pd.read_csv(f"{D}/primary_contrasts_by_window.csv").set_index("contrast")
for w in ["W0", "W1"]:
    x = R[(R.window == w) & (R.seed == 42)].iloc[0]
    for cn in ["PA1", "P1", "P2"]: assert abs(x[f"{cn}_pp"] - PRT.loc[cn, f"d_f1_pp_{w}"]) < 1e-9, (w, cn)
out = []
W0 = R[R.window == "W0"].set_index("seed"); W1 = R[R.window == "W1"].set_index("seed")
for c in ["f1_M1", "f1_K1", "f1_K4", "PA1_pp", "P1_pp", "P2_pp"]:
    k = 100 if c.startswith("f1") else 1; d = k * (W1[c] - W0[c])
    out.append(dict(quantity=c.replace("f1_", "macro-F1 ").replace("_pp", ""), unit="pp", n_seeds=len(SEEDS),
                    W0_seed42=k * W0.loc[42, c], W0_mean=k * W0[c].mean(), W0_sd=k * W0[c].std(ddof=1), W0_min=k * W0[c].min(), W0_max=k * W0[c].max(),
                    W1_seed42=k * W1.loc[42, c], W1_mean=k * W1[c].mean(), W1_sd=k * W1[c].std(ddof=1), W1_min=k * W1[c].min(), W1_max=k * W1[c].max(),
                    W1_minus_W0_seed42=d.loc[42], W1_minus_W0_mean=d.mean(), W1_minus_W0_sd=d.std(ddof=1), W1_minus_W0_min=d.min(), W1_minus_W0_max=d.max()))
SU = pd.DataFrame(out); SU.to_csv(f"{D}/seed_control_summary.csv", index=False)
print(R.round(4).to_string(index=False)); print(SU.round(2).to_string(index=False))
