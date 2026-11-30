"""REVISION 1, RA2 (docs/ANALYSIS_PLAN_revision1.md): empirical optimal batch-specific thresholds. POST HOC diagnostic, not a method:
the thresholds are chosen with the labels of the held-out batches.

Candidates, per held-out batch: every unique score of the arm in that batch (Overripe if score >= t) plus t = +inf (every session Ripe);
the smallest score gives "every session Overripe", so both constant-class boundaries are included.
Two optima per arm:
  (a) batchwise: each batch's macro-F1 (Ripe, Overripe) maximized separately, the predictions pooled (the v2.3.0 calculation of
      src/foundation/posthoc_oracle_headroom.py, now with the all-Ripe boundary; smallest maximizing threshold, as there);
  (b) joint: exhaustive search over the product of the three candidate sets for the triple that maximizes the POOLED endpoint macro-F1
      over the 104 sessions. Ties: the first triple with batches in the order Immature, Mature, Overmature and thresholds ascending
      (= first maximum of the C-ordered grid).
Ties are decided exactly: two different values of the pooled macro-F1 are sums of two fractions with denominators < 400 and so differ by
more than 1e-11; values within TOL = 1e-12 of the maximum are the same rational number.
Uncertainty: fruit-cluster bootstrap exactly as evaluate.paired (2,000 resamples, numpy default_rng(42), fruits drawn with replacement
over the whole 104-session population). In every resample the thresholds of every optimized arm are RE-OPTIMIZED on the resample
(candidates: the scores present in the resample, plus +inf).
  optimism  = mean over resamples of [score of the resample-optimal thresholds on the resample - their score on the original sample]
  corrected = apparent optimum - optimism
  percentile intervals (2.5, 97.5) of the re-optimized statistic; for comparison only, intervals with the thresholds held fixed
  (evaluate.paired on the optimal predictions, the v2.3.0 treatment) and the shipped v2.3.0 rows.
The vectorized joint search is checked against explicit loops (all arms, original sample; sklearn f1_score for the contrast arms;
materialized resamples for the first N_CHECK resamples of the contrast arms).

usage (repo root): python src/revision1/oracle_thresholds.py [OUT_DIR]        (OUT_DIR default results/revision1/oracle_threshold)
inputs as src/foundation/posthoc_oracle_headroom.py (ROUND_V21, ROUND4_DIR, ROUND5_DIR, ROUND6_DIR, ROUND7_IN);
ROUND7_SHIPPED (default results/round7) = directory of the v2.3.0 tables that are quoted for comparison.
"""
import os, sys, json, itertools
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "foundation"))
os.environ.setdefault("R5_EMB", "work/r5_embeddings")
import round5 as r
ev = r.ev; B = r.B
OUT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("REV1_ORACLE_DIR", "results/revision1/oracle_threshold"); os.makedirs(OUT, exist_ok=True)
R7 = os.environ.get("ROUND7_IN", "results/round7"); SHIPPED = os.environ.get("ROUND7_SHIPPED", "results/round7")
N_BOOT, SEED, TOL, CHUNK, N_CHECK = ev.N_BOOT, ev.SEED, 1e-12, 100, 25
assert (N_BOOT, SEED) == (2000, 42) and B == ["Immature", "Mature", "Overmature"]

d, T, A, pop, lab, fb, ff = r.context()
y = T.loc[pop, "y"].values.astype(int); bat = T.loc[pop, "Maturity_Stage"].values; fruit = T.loc[pop, "fruit_id"].values.astype(int)
assert set(y) == {1, 2} and len(y) == 104
mf1 = lambda yy, pp: f1_score(yy, pp, labels=[1, 2], average="macro", zero_division=0)

# ---------------------------------------------------------------- scores (higher = more Overripe) and predictions as used (as the shipped script)
S, U = {}, {}
PS = pd.read_parquet(f"{r.R5}/probe_sessions.parquet")
for (m, sp), g in PS.groupby(["model", "split"]):
    if sp == "lobo":
        q = g.set_index("session_id").loc[pop, ["p_Ripe", "p_Overripe"]].values; S[m] = q[:, 1]; U[m] = 1 + q.argmax(1)
R5_SINGLE = sorted(k for k in S if k != "F3")                 # every round-5 frozen probe on one encoder (audio A*, vision V-<modality>-<encoder>)
S["F1"] = np.mean([S[k] for k in ["A1", "V-thermal-DINO", "V-ms-DINO", "V-rgb-DINO"]], 0); U["F1"] = np.where(S["F1"] > 0.5, 2, 1)
L1 = pd.read_parquet(f"{r.V21}/lobo_cnn_sessions.parquet"); g = L1[L1.variant == "M0"].set_index("session_id").loc[pop]
S["CDR_RO"] = (g.p_Overripe / (g.p_Ripe + g.p_Overripe)).values; U["CDR_RO"] = 1 + g[["p_Ripe", "p_Overripe"]].values.argmax(1)
for n, paths in [("K1", [f"{r.R4}/cnn/current/paired_lobo_{b}.npy" for b in B]), ("A1ft", [f"{r.R5}/ft/beats_ft_lobo_{b}.npy" for b in B])]:
    K = r.r4.knock_sessions(paths).loc[pop]; S[n] = (K.p_Overripe / (K.p_Ripe + K.p_Overripe)).values; U[n] = 1 + K[["p_Ripe", "p_Overripe"]].values.argmax(1)
P6 = pd.read_parquet(f"{r.R6}/probe_sessions_with_intake.parquet"); U["R6"], info6 = r._anchored(P6, "F3", pop, bat)
# R6's own score: the shifted R/O logit of the round-6 F3 refit (the quantity r._anchored thresholds at 0)
L6 = P6[(P6.model == "F3") & (P6.split == "lobo") & (P6.role == "endpoint")]; z6 = np.zeros(len(pop))
for b in B:
    k = bat == b; e = L6[L6.held_out == b].set_index("session_id").loc[np.asarray(pop)[k], ["p_Ripe", "p_Overripe"]].values
    z6[k] = r._logit(e) + info6[b]["shift_logit"]
S["R6"] = z6; assert (np.where(z6 > 0, 2, 1) == U["R6"]).all()
RS = pd.read_parquet(f"{R7}/rta_sessions.parquet")
for m in ["R7", "R7-nc", "R7-ce", "R7-A", "R7-noRGB"]:
    E = RS[(RS.model == m) & (RS.split == "lobo") & (RS.role == "endpoint")].set_index("session_id").loc[pop]; S[m] = E.score.values; U[m] = E.pred.values.astype(int)
S6 = pd.read_csv(f"{r.R6}/scores.csv").query("split == 'lobo' and batch == 'pooled'").set_index("model").macro_f1_RO
S7 = pd.read_csv(f"{R7}/scores.csv").query("split == 'lobo' and batch == 'pooled'").set_index("model").macro_f1_RO
for m, ref in [("CDR_RO", S6), ("K1", S6), ("F3", S6), ("R6", S6), ("R7", S7), ("R7-ce", S7)]:
    assert abs(mf1(y, U[m]) - ref[m]) < 1e-9, m                                      # predictions as used reproduce the shipped scores

PLAN_ARMS = ["CDR_RO", "K1"] + R5_SINGLE + ["A1ft", "F1", "F3", "R6", "R7", "R7-nc", "R7-ce"]
EXTRA_ARMS = ["R7-A", "R7-noRGB"]                              # not in the plan's list; in the v2.3.0 table, kept for continuity
ARMS = PLAN_ARMS + EXTRA_ARMS
for m in ARMS: assert np.isfinite(S[m]).all() and set(np.unique(U[m])) <= {1, 2}, m

# ---------------------------------------------------------------- machinery
KB = [np.flatnonzero(bat == b) for b in B]; yO = (y == 2).astype(float)
fr = np.unique(fruit); fi = np.searchsorted(fr, fruit)
rng = np.random.default_rng(SEED)
WF = np.stack([np.bincount(rng.integers(0, len(fr), len(fr)), minlength=len(fr)) for _ in range(N_BOOT)]).astype(float)   # as evaluate.paired
WS = WF[:, fi]                                                 # session weights, (N_BOOT, 104)


def mf(a, p, nO, n):
    """macro-F1 over Ripe/Overripe from a = true Overripe predicted Overripe, p = predicted Overripe, nO = true Overripe, n = sessions
    (weighted counts; a class with no true and no predicted member scores 0, as evaluate.ro_f1 and f1_score(zero_division=0))"""
    nR = n - nO; tR = nR - (p - a); dO = p + nO; dR = (n - p) + nR
    return 0.5 * (np.where(dO > 0, 2 * a / np.maximum(dO, 1e-12), 0.0) + np.where(dR > 0, 2 * tR / np.maximum(dR, 1e-12), 0.0))


def first_max(V):
    """row-wise index of the first entry within TOL of the row maximum (exact first maximum, see module docstring)"""
    return (V >= V.max(1, keepdims=True) - TOL).argmax(1)


class Arm:
    def __init__(self, s):
        self.ts, self.G, self.E = [], [], []
        for k in KB:
            ts = np.append(np.unique(s[k]), np.inf)             # ascending candidates; the last one is +inf (all Ripe)
            self.ts.append(ts); self.G.append((s[k][None, :] >= ts[:, None]).astype(float))            # (K, n_b): predicted Overripe
            self.E.append((s[k][None, :] == ts[:-1, None]).astype(float))                               # (K-1, n_b): score present
        self.K = tuple(len(t) for t in self.ts)

    def counts(self, W):
        """W (R, 104) session weights -> per batch a, p (R, K), nO, n (R,), valid candidates (R, K)"""
        out = []
        for j, k in enumerate(KB):
            w = W[:, k]; a = (w * yO[k]) @ self.G[j].T; p = w @ self.G[j].T
            v = np.concatenate([(w @ self.E[j].T) > 0, np.ones((len(w), 1), bool)], 1)
            out.append((a, p, (w * yO[k]).sum(1), w.sum(1), v))
        return out

    def optimize(self, W):
        """-> idx_bw, idx_joint (R, 3) candidate indices; f_bw, f_joint (R,) pooled macro-F1 on W at those thresholds"""
        C = self.counts(W); R = len(W); ar = np.arange(R); ibw = np.zeros((R, 3), int)
        for j, (a, p, nO, n, v) in enumerate(C):
            ibw[:, j] = first_max(np.where(v, mf(a, p, nO[:, None], n[:, None]), -np.inf))
        (a1, p1, o1, n1, v1), (a2, p2, o2, n2, v2), (a3, p3, o3, n3, v3) = C
        a = a1[:, :, None, None] + a2[:, None, :, None] + a3[:, None, None, :]; p = p1[:, :, None, None] + p2[:, None, :, None] + p3[:, None, None, :]
        V = mf(a, p, (o1 + o2 + o3)[:, None, None, None], (n1 + n2 + n3)[:, None, None, None])
        V[~(v1[:, :, None, None] & v2[:, None, :, None] & v3[:, None, None, :])] = -np.inf
        flat = first_max(V.reshape(R, -1)); ijo = np.stack(np.unravel_index(flat, self.K), 1)
        return ibw, ijo, self.score(W, ibw, C), V.reshape(R, -1)[ar, flat]

    def score(self, W, idx, C=None):
        """pooled macro-F1 on weights W (R, 104) of the thresholds idx (R, 3)"""
        C = self.counts(W) if C is None else C; ar = np.arange(len(W))
        return mf(sum(C[j][0][ar, idx[:, j]] for j in range(3)), sum(C[j][1][ar, idx[:, j]] for j in range(3)),
                  sum(C[j][2] for j in range(3)), sum(C[j][3] for j in range(3)))

    def predict(self, s, idx):
        p = np.zeros(len(s), int)
        for j, k in enumerate(KB): p[k] = np.where(s[k] >= self.ts[j][idx[j]], 2, 1)
        return p

    def thresholds(self, idx):
        return tuple(float(self.ts[j][idx[j]]) for j in range(3))


def brute(s, yy, bb, sk=False):
    """explicit triple loop over the candidate sets of the sample (s, yy, bb), integer counts -> best pooled macro-F1, its thresholds.
    sk=True: the prediction vector of every triple is built and scored with sklearn f1_score instead"""
    ks = [np.flatnonzero(bb == b) for b in B]; cands = [list(np.unique(s[k])) + [np.inf] for k in ks]
    pre = [[(s[k] >= t) for t in c] for k, c in zip(ks, cands)]
    cnt = [[(int((q & (yy[k] == 2)).sum()), int(q.sum())) for q in P] for k, P in zip(ks, pre)]
    nO = int((yy == 2).sum()); n = len(yy); nR = n - nO; best, arg = -1.0, None; pred = np.ones(n, int)
    for i1, i2, i3 in itertools.product(range(len(cands[0])), range(len(cands[1])), range(len(cands[2]))):
        if sk:
            for k, P, i in zip(ks, pre, (i1, i2, i3)): pred[k] = np.where(P[i], 2, 1)
            f = mf1(yy, pred)
        else:
            a = cnt[0][i1][0] + cnt[1][i2][0] + cnt[2][i3][0]; p = cnt[0][i1][1] + cnt[1][i2][1] + cnt[2][i3][1]; tR = nR - (p - a)
            f = 0.5 * ((2 * a / (p + nO) if p + nO > 0 else 0.0) + (2 * tR / (n - p + nR) if n - p + nR > 0 else 0.0))
        if f > best + TOL: best, arg = f, (float(cands[0][i1]), float(cands[1][i2]), float(cands[2][i3]))
    return best, arg


# ---------------------------------------------------------------- per arm: apparent optima, bootstrap with re-optimization
ONE = np.ones((1, len(y))); ship = pd.read_csv(f"{SHIPPED}/posthoc_oracle_headroom.csv").set_index("model")
CU = {m: ev.ro_counts(y, U[m], fruit, fr) for m in ARMS}; BU = {m: ev.ro_f1(WF @ CU[m]) for m in ARMS}     # as used, per resample (as evaluate.paired)
q95 = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
AR, O, IJ, BOOT, rows, brows, ver = {}, {}, {}, {}, [], [], dict(brute_original=[], brute_sklearn=[], brute_resamples=[])
for m in ARMS:
    s = S[m]; arm = AR[m] = Arm(s)
    ibw, ijo, fbw, fjo = arm.optimize(ONE); ibw, ijo, fbw, fjo = ibw[0], ijo[0], float(fbw[0]), float(fjo[0]); IJ[m] = ijo
    pbw, pjo = arm.predict(s, ibw), arm.predict(s, ijo); O[(m, "batchwise")], O[(m, "joint")] = pbw, pjo
    assert abs(mf1(y, pbw) - fbw) < 1e-12 and abs(mf1(y, pjo) - fjo) < 1e-12 and fjo >= fbw - TOL, m
    # v2.3.0 calculation (observed scores only), recomputed here and compared with the shipped table
    p23 = np.zeros(len(y), int)
    for k in KB:
        ts = np.unique(s[k]); f = [mf1(y[k], np.where(s[k] >= t, 2, 1)) for t in ts]; p23[k] = np.where(s[k] >= ts[int(np.argmax(f))], 2, 1)
    f23 = mf1(y, p23)
    if m in ship.index: assert abs(f23 - ship.macro_f1_oracle_pooled[m]) < 1e-9 and abs(mf1(y, U[m]) - ship.macro_f1_as_used[m]) < 1e-9, m
    # brute-force check of the vectorized joint search on the original sample
    fb_, tb_ = brute(s, y, bat); ok = bool(abs(fb_ - fjo) < 1e-12 and tb_ == arm.thresholds(ijo)); assert ok, (m, fb_, fjo, tb_)
    ver["brute_original"].append(dict(model=m, n_triples=int(np.prod(arm.K)), joint_vectorized=fjo, joint_loop=fb_, same_value_and_thresholds=ok))
    # bootstrap, thresholds re-optimized in every resample
    bo = {k: [] for k in ["ibw", "ijo", "fbw", "fjo", "tbw", "tjo"]}
    for c in range(0, N_BOOT, CHUNK):
        W = WS[c:c + CHUNK]; i1, i2, f1_, f2_ = arm.optimize(W); O1 = np.repeat(ONE, len(W), 0)
        bo["ibw"].append(i1); bo["ijo"].append(i2); bo["fbw"].append(f1_); bo["fjo"].append(f2_)
        bo["tbw"].append(arm.score(O1, i1)); bo["tjo"].append(arm.score(O1, i2))          # the resample's thresholds on the original sample
    bo = {k: np.concatenate(v) for k, v in bo.items()}; BOOT[m] = bo
    assert (bo["fjo"] >= bo["fbw"] - TOL).all() and (bo["tjo"] <= fjo + TOL).all() and (bo["tbw"] <= fjo + TOL).all(), m
    op_bw, op_jo = float((bo["fbw"] - bo["tbw"]).mean()), float((bo["fjo"] - bo["tjo"]).mean())
    rows.append(dict(
        model=m, in_plan_list=m in PLAN_ARMS, n_triples=int(np.prod(arm.K)), macro_f1_as_used=mf1(y, U[m]),
        batchwise_v230_observed_scores_only=f23, batchwise=fbw, joint=fjo, joint_minus_batchwise_pp=100 * (fjo - fbw),
        sessions_changed_joint_vs_batchwise=int((pbw != pjo).sum()), batches_with_different_threshold=int((ibw != ijo).sum()),
        joint_minus_as_used_pp=100 * (fjo - mf1(y, U[m])),
        batchwise_optimism_pp=100 * op_bw, batchwise_corrected=fbw - op_bw, batchwise_ci_lo=q95(bo["fbw"])[0], batchwise_ci_hi=q95(bo["fbw"])[1],
        joint_optimism_pp=100 * op_jo, joint_corrected=fjo - op_jo, joint_ci_lo=q95(bo["fjo"])[0], joint_ci_hi=q95(bo["fjo"])[1],
        boot_mean_joint_on_resample=float(bo["fjo"].mean()), boot_mean_joint_thresholds_on_original=float(bo["tjo"].mean()),
        boot_mean_joint_minus_batchwise_pp=float(100 * (bo["fjo"] - bo["fbw"]).mean()),
        boot_frac_joint_above_batchwise=float(((bo["fjo"] - bo["fbw"]) > TOL).mean())))
    for j, (b, k) in enumerate(zip(B, KB)):
        e = dict(model=m, batch=b, n=len(k), n_ripe=int((y[k] == 1).sum()), n_overripe=int((y[k] == 2).sum()), n_candidates=arm.K[j],
                 frac_overripe_as_used=float((U[m][k] == 2).mean()), macro_f1_as_used=mf1(y[k], U[m][k]))
        for nm, ix, pp in [("batchwise", ibw, pbw), ("joint", ijo, pjo)]:
            e[f"threshold_{nm}"] = float(arm.ts[j][ix[j]]); e[f"threshold_rank_{nm}"] = int(ix[j])
            e[f"frac_overripe_{nm}"] = float((pp[k] == 2).mean()); e[f"macro_f1_{nm}"] = mf1(y[k], pp[k])
            e[f"boundary_{nm}"] = "all_Ripe" if (pp[k] == 1).all() else "all_Overripe" if (pp[k] == 2).all() else "none"
        e["sessions_changed_joint_vs_batchwise"] = int((pbw[k] != pjo[k]).sum()); brows.append(e)
arms = pd.DataFrame(rows); arms.to_csv(f"{OUT}/oracle_thresholds_arms.csv", index=False); ai = arms.set_index("model")
pd.DataFrame(brows).to_csv(f"{OUT}/oracle_thresholds_by_batch.csv", index=False)

# R6 = F3 plus a per-batch shift: same within-batch ranking, hence the same optima (plan: verified, not assumed)
rk = lambda v: np.unique(v, return_inverse=True)[1]
ver["r6_equals_f3"] = dict(
    same_within_batch_order=bool(all((rk(S["F3"][k]) == rk(S["R6"][k])).all() for k in KB)),
    same_joint_predictions=bool((O[("F3", "joint")] == O[("R6", "joint")]).all()), same_batchwise_predictions=bool((O[("F3", "batchwise")] == O[("R6", "batchwise")]).all()),
    max_abs_diff_apparent=float(max(abs(ai.loc["F3", c] - ai.loc["R6", c]) for c in ["batchwise", "joint", "batchwise_v230_observed_scores_only"])),
    max_abs_diff_bootstrap=float(max(np.abs(BOOT["F3"][k] - BOOT["R6"][k]).max() for k in ["fbw", "fjo", "tbw", "tjo"])),
    same_bootstrap_threshold_ranks=bool((BOOT["F3"]["ijo"] == BOOT["R6"]["ijo"]).all() and (BOOT["F3"]["ibw"] == BOOT["R6"]["ibw"]).all()),
    max_abs_prob_diff_round5_vs_round6_F3=float(np.abs(S["F3"] - L6.set_index("session_id").loc[pop, "p_Overripe"].values).max()))
assert ver["r6_equals_f3"]["same_joint_predictions"] and ver["r6_equals_f3"]["same_batchwise_predictions"] and ver["r6_equals_f3"]["max_abs_diff_bootstrap"] < 1e-12

# ---------------------------------------------------------------- contrasts
ship_c = pd.read_csv(f"{SHIPPED}/posthoc_oracle_headroom_contrasts.csv")
PLAN_CON = [("F3", "CDR_RO", "as used"), ("F3", "R6", "as used"), ("F3", "CDR_RO", "optimum")]
EXTRA_CON = [("R7", "CDR_RO", "as used"), ("R7", "CDR_RO", "optimum"), ("F1", "CDR_RO", "optimum"), ("A5", "CDR_RO", "optimum"), ("K1", "CDR_RO", "optimum")]   # the other v2.3.0 rows
con, draws = [], {}
for kind, fk, tk in [("joint", "fjo", "tjo"), ("batchwise", "fbw", "tbw")]:
    for cand, ref, rkind in PLAN_CON + EXTRA_CON:
        fc = float(ai.loc[cand, kind]); oc = float((BOOT[cand][fk] - BOOT[cand][tk]).mean())
        if rkind == "as used": fr_, orf, br, pr = mf1(y, U[ref]), 0.0, BU[ref], U[ref]
        else: fr_, orf, br, pr = float(ai.loc[ref, kind]), float((BOOT[ref][fk] - BOOT[ref][tk]).mean()), BOOT[ref][fk], O[(ref, kind)]
        db = 100 * (BOOT[cand][fk] - br); fx = ev.paired(y, pr, O[(cand, kind)], fruit)
        # the fixed-threshold interval recomputed with the resampling weights used here = evaluate.paired (same resamples)
        bfx = 100 * (ev.ro_f1(WF @ ev.ro_counts(y, O[(cand, kind)], fruit, fr)) - ev.ro_f1(WF @ ev.ro_counts(y, pr, fruit, fr)))
        assert abs(q95(bfx)[0] - fx["ci_f1_lo_pp"]) < 1e-9 and abs(q95(bfx)[1] - fx["ci_f1_hi_pp"]) < 1e-9 and abs(fx["d_f1_pp"] - 100 * (fc - fr_)) < 1e-9
        name = f"{cand} {kind} optimum - {ref} {'as used' if rkind == 'as used' else kind + ' optimum'}"; draws[name] = db
        row = dict(contrast=name, optimum=kind, candidate=cand, reference=ref, reference_kind=rkind, in_plan=((cand, ref, rkind) in PLAN_CON and kind == "joint"),
                   d_f1_pp=100 * (fc - fr_), ci_reopt_lo_pp=q95(db)[0], ci_reopt_hi_pp=q95(db)[1], boot_mean_pp=float(db.mean()),
                   frac_resamples_d_gt_0=float((db > 1e-9).mean()), frac_resamples_d_ge_5pp=float((db >= 5 - 1e-9).mean()),
                   optimism_candidate_pp=100 * oc, optimism_reference_pp=100 * orf, d_f1_optimism_corrected_pp=100 * ((fc - oc) - (fr_ - orf)),
                   ci_fixed_lo_pp=fx["ci_f1_lo_pp"], ci_fixed_hi_pp=fx["ci_f1_hi_pp"], p_perm_fixed=fx["p_perm"], sessions_changed=fx["sessions_changed"])
        sc = ship_c[(ship_c.candidate == f"{cand} (oracle)") & (ship_c.reference == f"{ref} ({'as used' if rkind == 'as used' else 'oracle'})")]
        assert len(sc) == 1
        row.update(v230_d_f1_pp=float(sc.d_f1_pp.iloc[0]), v230_ci_fixed_lo_pp=float(sc.ci_f1_lo_pp.iloc[0]), v230_ci_fixed_hi_pp=float(sc.ci_f1_hi_pp.iloc[0])); con.append(row)
con = pd.DataFrame(con); con.to_csv(f"{OUT}/oracle_thresholds_contrasts.csv", index=False)
D = pd.DataFrame({"resample": np.arange(N_BOOT)})
for m in ["F3", "CDR_RO"]:
    for k, nm in [("fjo", "joint_on_resample"), ("tjo", "joint_thresholds_on_original"), ("fbw", "batchwise_on_resample"), ("tbw", "batchwise_thresholds_on_original")]: D[f"{m}_{nm}"] = BOOT[m][k]
for m in ["CDR_RO", "R6"]: D[f"{m}_as_used_on_resample"] = BU[m]
for c in con[con.in_plan].contrast: D[f"d_pp: {c}"] = draws[c]
D.to_csv(f"{OUT}/oracle_thresholds_bootstrap_draws.csv", index=False)

# ---------------------------------------------------------------- further brute-force checks (contrast arms)
for m in ["F3", "CDR_RO", "R6"]:                              # every triple's prediction vector scored with sklearn f1_score
    fb_, tb_ = brute(S[m], y, bat, sk=True); ok = bool(abs(fb_ - ai.loc[m, "joint"]) < 1e-12 and tb_ == AR[m].thresholds(IJ[m])); assert ok, m
    ver["brute_sklearn"].append(dict(model=m, joint_vectorized=float(ai.loc[m, "joint"]), joint_loop_sklearn_f1=fb_, same_value_and_thresholds=ok))
for m in ["F3", "CDR_RO"]:                                    # materialized resamples: optimum, thresholds and their score on the original sample
    for i in range(N_CHECK):
        ix = np.repeat(np.arange(len(y)), WS[i].astype(int)); fb_, tb_ = brute(S[m][ix], y[ix], bat[ix]); pr = np.zeros(len(y), int)
        for j, k in enumerate(KB): pr[k] = np.where(S[m][k] >= tb_[j], 2, 1)
        ok = bool(abs(fb_ - BOOT[m]["fjo"][i]) < 1e-12 and tb_ == AR[m].thresholds(BOOT[m]["ijo"][i]) and abs(mf1(y, pr) - BOOT[m]["tjo"][i]) < 1e-12); assert ok, (m, i)
        ver["brute_resamples"].append(dict(model=m, resample=i, same_value_thresholds_and_original_score=ok))
ver.update(n_boot=N_BOOT, seed=SEED, n_sessions=int(len(y)), n_fruits=int(len(fr)), sessions_per_batch=[int(len(k)) for k in KB], tie_tolerance=TOL,
           shipped_v230_recomputed_within_1e9=[m for m in ship.index if m in ARMS], plan_arms=PLAN_ARMS, extra_arms=EXTRA_ARMS, round5_single_encoder_arms=R5_SINGLE)
json.dump(ver, open(f"{OUT}/verification.json", "w"), indent=1)
print("written:", OUT, "(oracle_thresholds_arms.csv, _by_batch.csv, _contrasts.csv, _bootstrap_draws.csv, verification.json)  POST HOC")
