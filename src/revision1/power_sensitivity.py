"""Revision 1, RA4 (docs/ANALYSIS_PLAN_revision1.md): sensitivity of the fruit-level planning calculation to the variance source and
to the decision rule (Reviewer 2 comment 11, Reviewer 4 comment 7).  Post hoc; replaces nothing in docs/protocol.

usage (repo root):  python src/revision1/power_sensitivity.py        -> results/revision1/power/ (REV1_POWER_OUT overrides)

What the shipped script (src/protocol/power_analysis.py) does, read from its code:
  variance source   paired per-fruit counts of F1 (equal-weight mean of the Ripe/Overripe probabilities of A1, V-thermal-DINO, V-ms-DINO,
                    V-rgb-DINO in results/round5/probe_sessions.parquet, split lobo) against CDR-RO (variant M0 of
                    results/v21/lobo_cnn_sessions.parquet, argmax over Ripe/Overripe), 104 endpoint sessions of 103 fruits;
  scaling           half-width of the fruit-cluster percentile bootstrap interval on batch-stratified fruit resamples -> c / sqrt(fruits);
  analytic power    Phi(delta / sigma - 1.96), sigma = c / (1.96 sqrt(fruits)): the probability that the lower bound of the 95% interval
                    is above zero.  The tabulated requirements (786 / 401 / 197 sessions) and the curves of the figure come from this
                    formula: no 3 pp minimum, no permutation test;
  simulation        (points of the figure, columns power_*_sim) counts `lo > 0 and d_point >= 0.03`: interval lower bound above zero and a
                    gain of at least 3 pp; no permutation test.
This script recomputes, for the three variance sources F1 - CDR-RO, R6 - CDR-RO and F3 - CDR-RO on the same 104 sessions:
  A  the half-width scaling with the shipped procedure and seeds (the F1 rows must equal docs/protocol/power_halfwidth_scaling.csv), and on
     the same resamples the critical value of the fruit-level permutation test (the gain at which p < 0.05, respectively p < 0.025);
     a resampling interval for the scaling constant (1,000 batch-stratified fruit resamples with replacement);
  B  fruits and endpoint sessions for 80% power, normal model as shipped (d_hat ~ N(delta, sigma^2)), under
       ci_excl0            lower bound of the 95% interval > 0                                            [rule (i); shipped formula]
       ci_excl0_gain3      (i) and gain >= 3 pp                                                           [rule of the shipped simulation]
       complete            gain >= 3 pp, lower bound > 0, permutation p < 0.05                            [rule (ii): Section 3.4, one primary contrast]
       complete_holm2      as complete with p < 0.025 (smaller of two Holm-adjusted primary contrasts)    [supplementary]
     success = d_hat > max(3, c/sqrt(n), c_perm/sqrt(n));
  C  a simulation that applies the registered computation itself to every simulated harvest (point gain, 2,000-resample fruit-cluster
     percentile bootstrap, 20,000 fruit-level permutations, p = (count + 1)/(N + 1)): candidates with an imposed gain are built from each
     source arm exactly as in the shipped script (40 variants, seed 7), fruits are resampled with replacement within batch; the same
     resampled fruits, bootstrap weights and permutations are used for the three sources (common random numbers).
Between-harvest variation is not modelled (src/protocol/harvest_scenarios.py).
Environment switches (defaults give the reported results): REV1_POWER_R (1000 replicates per cell), REV1_POWER_FRACS, REV1_POWER_OUT.
Seeds: scaling 2026 / replicate index (as shipped); permutation critical values [20261130, 11, 10*frac, rep]; constant interval
[20261130, 12] and [20261130, 13, draw]; candidates 7; simulation [20261130, 21, 10*frac, rep]; interval of the simulated requirement
[20261130, 31, source, delta, rule].
Runtime about 25 min on 4 cores.
"""
import os, sys, time, json
import numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
from sklearn.metrics import f1_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "foundation"))
import round5 as r5
ev = r5.ev
OUT = os.environ.get("REV1_POWER_OUT", "results/revision1/power"); os.makedirs(OUT, exist_ok=True)
SHIPPED = os.environ.get("PROTOCOL_SHIPPED", "docs/protocol")
R_SIM = int(os.environ.get("REV1_POWER_R", "1000"))
FRACS_SIM = [float(x) for x in os.environ.get("REV1_POWER_FRACS", "1,1.5,2,3,4,6,8,10,12").split(",")]
SOURCES = ["F1", "R6", "F3"]; DELTAS = [5, 7, 10]; SEED0 = 20261130
N_BOOT, N_PERM = ev.N_BOOT, ev.N_PERM                      # 2000, 20000 (registered)
SESS_PER_FRUIT = 104 / 103; Z80 = norm.ppf(0.8); MIN_GAIN = 3.0
RULES = ["ci_excl0", "ci_excl0_gain3", "complete", "complete_holm2"]
RULE_TEXT = {"ci_excl0": "(i) lower bound of the 95% interval > 0", "ci_excl0_gain3": "(i) and gain >= 3 pp (shipped simulation)",
             "complete": "(ii) gain >= 3 pp, lower bound > 0, permutation p < 0.05", "complete_holm2": "(ii) with p < 0.025 (Holm, two primary contrasts)"}
t0 = time.time()

# ------------------------------------------------------------------ data: the population and arms of the shipped script and of round 6
T = pd.read_csv("results/session_table.csv", low_memory=False).set_index("session_id")
P5 = pd.read_parquet(f"{r5.R5}/probe_sessions.parquet"); pop = sorted(P5[(P5.split == "lobo") & (P5.model == "F3")].session_id)   # shipped definition
y = T.loc[pop, "y"].values.astype(int); fruit = T.loc[pop, "fruit_id"].values.astype(int); bat = T.loc[pop, "Maturity_Stage"].values
assert len(pop) == 104 and len(np.unique(fruit)) == 103 and set(y) <= {1, 2}
P6 = pd.read_parquet(f"{r5.R6}/probe_sessions_with_intake.parquet"); P6 = pd.concat([P6, r5._f1_rows(P6)], ignore_index=True)
E = P6[(P6.role == "endpoint") & (P6.split == "lobo")]
preds = {m: 1 + E[E.model == m].set_index("session_id").loc[pop, ["p_Ripe", "p_Overripe"]].values.argmax(1) for m in ["F1", "F3"]}
preds.update(r5._references_lobo(pop, y)); preds["R6"], _ = r5._anchored(P6, "F3", pop, bat)
# the F1 of the shipped script (round-5 file) is the same vector
F1s = np.mean([P5[(P5.split == "lobo") & (P5.model == m)].set_index("session_id").loc[pop][["p_Ripe", "p_Overripe"]].values
               for m in ["A1", "V-thermal-DINO", "V-ms-DINO", "V-rgb-DINO"]], axis=0)
assert (1 + F1s.argmax(1) == preds["F1"]).all()
S6 = pd.read_csv(f"{r5.R6}/scores.csv").query("split == 'lobo' and batch == 'pooled'").set_index("model").macro_f1_RO
for m in SOURCES + ["CDR_RO"]: assert abs(ev.endpoint_scores(y, preds[m])["macro_f1_RO"] - S6[m]) < 1e-9, m

fr = np.unique(fruit); F = len(fr); fi = np.searchsorted(fr, fruit)
fr_batch = pd.Series(bat, index=fruit).groupby(level=0).first().loc[fr].values; BATCHES = np.unique(fr_batch)
n_sess_per_fruit = np.bincount(fi, minlength=F)
C = {m: ev.ro_counts(y, preds[m], fruit, fr) for m in SOURCES + ["CDR_RO"]}; Cr = C["CDR_RO"]

# ------------------------------------------------------------------ harness: the three contrasts with the registered code
shipped = {"F1": pd.read_csv(f"{r5.R5}/primary_contrasts.csv").query("candidate == 'F1' and reference == 'CDR_RO'"),
           "R6": pd.read_csv(f"{r5.R6}/primary_contrast.csv").query("candidate == 'R6' and reference == 'CDR_RO'"),
           "F3": pd.read_csv(f"{r5.R5}/secondary_contrasts.csv").query("split == 'lobo' and candidate == 'F3' and reference == 'CDR_RO'")}
rows = []
for s in SOURCES:
    r = ev.paired(y, preds["CDR_RO"], preds[s], fruit); sh = shipped[s].iloc[0]
    rng = np.random.default_rng(ev.SEED); W = np.stack([np.bincount(rng.integers(0, F, F), minlength=F) for _ in range(N_BOOT)]).astype(float)
    bf = 100 * (ev.ro_f1(W @ C[s]) - ev.ro_f1(W @ Cr))
    dmax = max(abs(r[k] - sh[k]) for k in ["d_f1_pp", "ci_f1_lo_pp", "ci_f1_hi_pp", "p_perm"]); assert dmax < 1e-9, (s, dmax)
    rows.append(dict(variance_source=f"{s} - CDR-RO", macro_f1_candidate=S6[s], macro_f1_CDR_RO=S6["CDR_RO"], d_f1_pp=r["d_f1_pp"], ci_lo_pp=r["ci_f1_lo_pp"],
                     ci_hi_pp=r["ci_f1_hi_pp"], halfwidth_pp=(r["ci_f1_hi_pp"] - r["ci_f1_lo_pp"]) / 2, boot_sd_pp=bf.std(), p_perm=r["p_perm"],
                     sessions_changed=r["sessions_changed"], fruits_discordant=int((np.abs(C[s][:, :6] - Cr[:, :6]).sum(1) > 0).sum()),
                     max_abs_diff_vs_shipped_contrast=dmax))
CHK = pd.DataFrame(rows); CHK.to_csv(f"{OUT}/contrast_check.csv", index=False)
print(CHK.round(3).to_string(index=False), flush=True)


# ------------------------------------------------------------------ helpers
def perm_bits(rng, n_perm, n):
    """n_perm x n fair bits (0/1) as float32"""
    return np.unpackbits(np.frombuffer(rng.bytes((n_perm * n + 7) // 8), dtype=np.uint8))[: n_perm * n].reshape(n_perm, n).astype(np.float32)


def perm_null(Z, Cr_, Cc_):
    """|T| of the registered sign-swap permutation (evaluate.paired): A = (1-Z)Cr + Z Cc, B = Z Cr + (1-Z)Cc, T = f1(B) - f1(A)"""
    D = Cc_ - Cr_; k = np.abs(D).sum(1) > 0                       # fruits with identical counts do not change A or B
    ZD = (Z[:, k] @ D[k].astype(np.float32)).astype(np.float64)   # integer-valued, exact in float32
    return np.abs(ev.ro_f1(Cc_.sum(0) - ZD) - ev.ro_f1(Cr_.sum(0) + ZD))


def perm_crit(absT, alpha):
    """p = (#{|T| >= |d|} + 1)/(N + 1) < alpha  <=>  |d| > the (kmax+1)-th largest |T|"""
    N = len(absT); kmax = int(np.ceil(alpha * (N + 1) - 1 - 1e-9)) - 1
    return np.sort(absT)[N - (kmax + 1)]


def wilson(k, n, z=1.959963984540054):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# ------------------------------------------------------------------ A. half-width scaling (shipped procedure and seeds) + permutation critical value
def resample_fruits(frac, rng):                                # as shipped: without replacement up to 1.0, with replacement above
    idx = []
    for b in BATCHES:
        ib = np.where(fr_batch == b)[0]; k = int(round(frac * len(ib))); idx.append(rng.choice(ib, k, replace=frac > 1))
    return np.concatenate(idx)


def boot_diff(Cr_, Cc_, n_boot, seed):                         # as shipped
    n = len(Cr_); rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)]).astype(float)
    return ev.ro_f1(W @ Cc_) - ev.ro_f1(W @ Cr_)


FRACS_SCAL = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 3.0, 4.0]; R_SCAL = 60
rows = []
for s in SOURCES:
    rng0 = np.random.default_rng(2026)                         # the shipped stream, restarted per source: identical fruit resamples for the three sources
    for frac in FRACS_SCAL:
        for r in range(R_SCAL):
            idx = resample_fruits(frac, rng0); d = 100 * boot_diff(Cr[idx], C[s][idx], 1000, r); lo, hi = np.percentile(d, [2.5, 97.5])
            Z = perm_bits(np.random.default_rng([SEED0, 11, int(round(frac * 10)), r]), N_PERM, len(idx))
            aT = 100 * perm_null(Z, Cr[idx, :6], C[s][idx, :6])
            rows.append(dict(variance_source=s, frac=frac, rep=r, n_fruits=len(idx), n_sessions=int(n_sess_per_fruit[idx].sum()), halfwidth_pp=(hi - lo) / 2,
                             boot_sd_pp=d.std(), d_pp=100 * (ev.ro_f1(C[s][idx].sum(0)) - ev.ro_f1(Cr[idx].sum(0))),
                             perm_crit05_pp=perm_crit(aT, 0.05), perm_crit025_pp=perm_crit(aT, 0.025)))
    print(f"scaling {s} done {time.time() - t0:.0f}s", flush=True)
SCAL = pd.DataFrame(rows); SCAL.to_csv(f"{OUT}/halfwidth_scaling.csv", index=False)
ship = pd.read_csv(f"{SHIPPED}/power_halfwidth_scaling.csv"); mine = SCAL[SCAL.variance_source == "F1"][list(ship.columns)].reset_index(drop=True)
scal_diff = float(np.abs(mine.values.astype(float) - ship.values.astype(float)).max()); assert scal_diff < 1e-9, scal_diff

# resampling interval of the constant: batch-stratified fruit resamples with replacement at the present size
B_CI = 1000; rngci = np.random.default_rng([SEED0, 12]); cstar = {s: [] for s in SOURCES}
for b in range(B_CI):
    idx = np.concatenate([rngci.choice(np.where(fr_batch == k)[0], int((fr_batch == k).sum()), replace=True) for k in BATCHES])
    W = np.random.default_rng([SEED0, 13, b]).multinomial(F, np.full(F, 1.0 / F), size=1000).astype(float); Sr = ev.ro_f1(W @ Cr[idx])
    for s in SOURCES:
        lo, hi = np.percentile(100 * (ev.ro_f1(W @ C[s][idx]) - Sr), [2.5, 97.5]); cstar[s].append((hi - lo) / 2 * np.sqrt(F))

rows = []
for s in SOURCES:
    g = SCAL[SCAL.variance_source == s]; X = np.log(g.n_fruits.values); Y = np.log(g.halfwidth_pp.values); slope, icpt = np.polyfit(X, Y, 1)
    c = float(np.exp(np.mean(Y + 0.5 * X))); cs = np.array(cstar[s])
    rows.append(dict(variance_source=f"{s} - CDR-RO", c_halfwidth=c, c_lo=float(np.percentile(cs, 2.5)), c_hi=float(np.percentile(cs, 97.5)),
                     c_sessions=float(np.exp(np.mean(Y + 0.5 * np.log(g.n_sessions.values)))), free_exponent=slope, free_constant=float(np.exp(icpt)),
                     sigma_constant=c / 1.96, c_perm05=float(np.exp(np.mean(np.log(g.perm_crit05_pp.values) + 0.5 * X))),
                     c_perm025=float(np.exp(np.mean(np.log(g.perm_crit025_pp.values) + 0.5 * X))),
                     halfwidth_at_103_fruits=c / np.sqrt(103)))
K = pd.DataFrame(rows); K["perm05_over_halfwidth"] = K.c_perm05 / K.c_halfwidth; K["perm025_over_halfwidth"] = K.c_perm025 / K.c_halfwidth
K["c_ratio_to_F1"] = K.c_halfwidth / K.c_halfwidth.iloc[0]; K["n_ratio_to_F1"] = K.c_ratio_to_F1 ** 2
rat = {s: np.array(cstar[s]) / np.array(cstar["F1"]) for s in SOURCES}          # same resampled fruits and bootstrap weights for the three sources
K["c_ratio_to_F1_lo"] = [float(np.percentile(rat[s], 2.5)) for s in SOURCES]; K["c_ratio_to_F1_hi"] = [float(np.percentile(rat[s], 97.5)) for s in SOURCES]
K["share_of_resamples_c_above_F1"] = [float(np.mean(rat[s] > 1)) for s in SOURCES]
K["F1_rows_max_abs_diff_vs_shipped_scaling_csv"] = [scal_diff, np.nan, np.nan]
K.to_csv(f"{OUT}/scaling_constants.csv", index=False); print(K.round(3).T.to_string(), flush=True)
KC = K.set_index(K.variance_source.str.split(" ").str[0])


# ------------------------------------------------------------------ B. normal model (as shipped) under the four rules
def thr(rule, n, c, cp05, cp025):
    a = c / np.sqrt(n)
    if rule == "ci_excl0": return a
    if rule == "ci_excl0_gain3": return np.maximum(MIN_GAIN, a)
    if rule == "complete": return np.maximum(MIN_GAIN, np.maximum(a, cp05 / np.sqrt(n)))
    if rule == "complete_holm2": return np.maximum(MIN_GAIN, np.maximum(a, cp025 / np.sqrt(n)))
    raise ValueError(rule)


def power_model(rule, delta, n, c, cp05, cp025):
    n = np.asarray(n, float); return norm.cdf((delta - thr(rule, n, c, cp05, cp025)) / (c / (1.96 * np.sqrt(n))))


def n80_model(rule, delta, c, cp05, cp025):
    return brentq(lambda n: power_model(rule, delta, n, c, cp05, cp025) - 0.8, 2, 1e7, xtol=1e-9)


for d_ in DELTAS:                                              # rule (i) is the shipped closed form
    k0 = KC.loc["F1"]; assert abs(n80_model("ci_excl0", d_, k0.c_halfwidth, k0.c_perm05, k0.c_perm025) - (k0.c_halfwidth * (1.96 + Z80) / (1.96 * d_)) ** 2) < 1e-6

# ------------------------------------------------------------------ C. simulation with the registered computation
def make_candidate(p0, p_ref, target, rng):                    # as shipped (p_f1 -> p0)
    f = lambda p: f1_score(y, p, labels=[1, 2], average="macro")
    p = p0.copy(); d = 100 * (f(p) - f(p_ref)); other = np.where(y == 1, 2, 1)
    pool = list(rng.permutation(np.where((p != y) if target > d else (p == y))[0]))
    while pool:
        i = pool.pop(); q = p.copy(); q[i] = y[i] if target > d else other[i]; dq = 100 * (f(q) - f(p_ref))
        if abs(dq - target) < abs(d - target): p, d = q, dq
        else: break
    return p, d


CAND = {}; rows = []
for s in SOURCES:
    rngc = np.random.default_rng(7)
    for d_ in DELTAS:
        cs = [make_candidate(preds[s], preds["CDR_RO"], d_, rngc) for _ in range(40)]
        CAND[(s, d_)] = [ev.ro_counts(y, p, fruit, fr)[:, :6] for p, _ in cs]; ach = np.array([d for _, d in cs]); fl = np.array([(p != preds[s]).sum() for p, _ in cs])
        rows.append(dict(variance_source=f"{s} - CDR-RO", observed_gain_pp=float(CHK.d_f1_pp[SOURCES.index(s)]), delta_target_pp=d_, delta_imposed_mean_pp=ach.mean(),
                         delta_imposed_min_pp=ach.min(), delta_imposed_max_pp=ach.max(), predictions_flipped_min=int(fl.min()), predictions_flipped_max=int(fl.max()),
                         direction="none" if fl.max() == 0 else ("wrong -> correct" if d_ > CHK.d_f1_pp[SOURCES.index(s)] else "correct -> wrong")))
CA = pd.DataFrame(rows); CA.to_csv(f"{OUT}/simulation_candidates.csv", index=False); print(CA.round(2).to_string(index=False), flush=True)
IMP = CA.set_index(["variance_source", "delta_target_pp"]).delta_imposed_mean_pp
Cr6 = Cr[:, :6]; rep_rows = []
for frac in FRACS_SIM:
    for r in range(R_SIM):
        rng = np.random.default_rng([SEED0, 21, int(round(frac * 10)), r])
        idx = np.concatenate([rng.choice(np.where(fr_batch == b)[0], int(round(frac * (fr_batch == b).sum())), replace=True) for b in BATCHES]); n = len(idx)
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=N_BOOT).astype(float); Z = perm_bits(rng, N_PERM, n)
        Cr_ = Cr6[idx]; fr_boot = ev.ro_f1(W @ Cr_); fr_pt = ev.ro_f1(Cr_.sum(0))
        for s in SOURCES:
            for d_ in DELTAS:
                Cc_ = CAND[(s, d_)][r % 40][idx]; d = float(ev.ro_f1(Cc_.sum(0)) - fr_pt)
                lo, hi = np.percentile(ev.ro_f1(W @ Cc_) - fr_boot, [2.5, 97.5])
                p = (np.sum(perm_null(Z, Cr_, Cc_) >= abs(d) - 1e-12) + 1) / (N_PERM + 1)
                rep_rows.append((s, d_, frac, r, n, 100 * d, 100 * lo, 100 * hi, p))
    print(f"simulation frac {frac} done {time.time() - t0:.0f}s", flush=True)
REP = pd.DataFrame(rep_rows, columns=["variance_source", "delta_target_pp", "frac", "rep", "n_fruits", "d_pp", "ci_lo_pp", "ci_hi_pp", "p_perm"])
REP.to_parquet(f"{OUT}/power_simulation_replicates.parquet", index=False)
REP["ci_excl0"] = REP.ci_lo_pp > 0; REP["ci_excl0_gain3"] = REP.ci_excl0 & (REP.d_pp >= MIN_GAIN)
REP["complete"] = REP.ci_excl0_gain3 & (REP.p_perm < 0.05); REP["complete_holm2"] = REP.ci_excl0_gain3 & (REP.p_perm < 0.025)
REP["ci_upper_below0"] = REP.ci_hi_pp < 0; REP["perm_only"] = REP.p_perm < 0.05
rows = []
for (s, d_, frac), g in REP.groupby(["variance_source", "delta_target_pp", "frac"], sort=False):
    k = KC.loc[s]; nf = g.n_fruits.iloc[0]; R = len(g)
    row = dict(variance_source=f"{s} - CDR-RO", delta_target_pp=d_, delta_imposed_mean_pp=IMP[(f"{s} - CDR-RO", d_)], frac=frac, n_fruits=nf,
               n_sessions=nf * SESS_PER_FRUIT, replicates=R, mean_d_pp=g.d_pp.mean(), sd_d_pp=g.d_pp.std(ddof=1), mean_halfwidth_pp=((g.ci_hi_pp - g.ci_lo_pp) / 2).mean(),
               model_sigma_pp=k.c_halfwidth / (1.96 * np.sqrt(nf)), model_halfwidth_pp=k.c_halfwidth / np.sqrt(nf),
               n_upper_bound_below0=int(g.ci_upper_below0.sum()), power_perm_p05_alone=g.perm_only.mean())
    for rule in RULES:
        kk = int(g[rule].sum()); lo, hi = wilson(kk, R)
        row.update({f"hits_{rule}": kk, f"power_sim_{rule}": kk / R, f"power_sim_{rule}_lo": lo, f"power_sim_{rule}_hi": hi,
                    f"power_model_{rule}": float(power_model(rule, d_, nf, k.c_halfwidth, k.c_perm05, k.c_perm025))})
    rows.append(row)
SIM = pd.DataFrame(rows); SIM.to_csv(f"{OUT}/power_simulation.csv", index=False)


def probit_fit(x, k, n, a0, b0):
    """binomial probit regression P = Phi(a + b x), Fisher scoring; returns (a, b) or (nan, nan)"""
    a, b = a0, b0; X = np.column_stack([np.ones_like(x), x])
    for _ in range(100):
        eta = np.clip(a + b * x, -8, 8); p = np.clip(norm.cdf(eta), 1e-10, 1 - 1e-10); g = norm.pdf(eta)
        w = n * g * g / (p * (1 - p)); zz = eta + (k / n - p) / np.maximum(g, 1e-12)
        try: beta = np.linalg.solve((X * w[:, None]).T @ X, (X * w[:, None]).T @ zz)
        except np.linalg.LinAlgError: return np.nan, np.nan
        if not np.isfinite(beta).all(): return np.nan, np.nan
        if abs(beta[0] - a) + abs(beta[1] - b) < 1e-10: a, b = beta; break
        a, b = beta
    return a, b


def n80_sim(g, rule, a0, b0, rng, B=2000):
    x = np.sqrt(g.n_fruits.values.astype(float)); k = g[f"hits_{rule}"].values.astype(float); n = g.replicates.values.astype(float)
    a, b = probit_fit(x, k, n, a0, b0); est = ((Z80 - a) / b) ** 2 if b > 0 else np.nan; bs = []
    for _ in range(B):
        a_, b_ = probit_fit(x, rng.binomial(n.astype(int), k / n).astype(float), n, a, b); bs.append(((Z80 - a_) / b_) ** 2 if b_ > 0 else np.nan)
    bs = np.array(bs); ok = np.isfinite(bs)
    return est, (np.percentile(bs[ok], 2.5) if ok.any() else np.nan), (np.percentile(bs[ok], 97.5) if ok.any() else np.nan), int((~ok).sum())


# ------------------------------------------------------------------ planning numbers by variance source and rule
rows = []; ref = {}
for si, s in enumerate(SOURCES):
    k = KC.loc[s]; f_lo, f_hi = k.c_lo / k.c_halfwidth, k.c_hi / k.c_halfwidth
    for d_ in DELTAS:
        for ri, rule in enumerate(RULES):
            nm = n80_model(rule, d_, k.c_halfwidth, k.c_perm05, k.c_perm025)
            nlo = n80_model(rule, d_, k.c_lo, k.c_perm05 * f_lo, k.c_perm025 * f_lo); nhi = n80_model(rule, d_, k.c_hi, k.c_perm05 * f_hi, k.c_perm025 * f_hi)
            g = SIM[(SIM.variance_source == f"{s} - CDR-RO") & (SIM.delta_target_pp == d_)]
            est, slo, shi, nfail = n80_sim(g, rule, -1.96, 1.96 * d_ / k.c_halfwidth, np.random.default_rng([SEED0, 31, si, d_, ri]))
            if s == "F1" and rule == "ci_excl0": ref[d_] = nm
            a = k.c_halfwidth / np.sqrt(nm); pcrit = (k.c_perm05 if rule == "complete" else k.c_perm025 if rule == "complete_holm2" else 0) / np.sqrt(nm)
            fl = MIN_GAIN if rule != "ci_excl0" else 0
            rows.append(dict(variance_source=f"{s} - CDR-RO", rule=rule, rule_text=RULE_TEXT[rule], delta_pp=d_, fruits_80pct=nm, sessions_80pct=nm * SESS_PER_FRUIT,
                             sessions_80pct_c_lo=nlo * SESS_PER_FRUIT, sessions_80pct_c_hi=nhi * SESS_PER_FRUIT,
                             binding_condition_at_n80=["interval", "permutation", "minimum gain"][int(np.argmax([a, pcrit, fl]))],
                             sim_delta_imposed_mean_pp=IMP[(f"{s} - CDR-RO", d_)], sim_fruits_80pct=est, sim_sessions_80pct=est * SESS_PER_FRUIT,
                             sim_sessions_80pct_lo=slo * SESS_PER_FRUIT, sim_sessions_80pct_hi=shi * SESS_PER_FRUIT,
                             sim_within_simulated_range=bool(g.n_fruits.min() <= est <= g.n_fruits.max()) if np.isfinite(est) else False, sim_failed_refits=nfail))
PL = pd.DataFrame(rows)
PL["ratio_to_shipped_F1_rule_i"] = [r.fruits_80pct / ref[r.delta_pp] for r in PL.itertuples()]
PL["enrolment_10pct_attrition"] = np.ceil(PL.sessions_80pct / 0.9).astype(int)       # as in the protocol (401 / 0.9 -> 446)
PL.to_csv(f"{OUT}/planning_numbers.csv", index=False)
# shipped numbers are reproduced by the F1 / rule (i) rows
shp = {5: 786, 7: 401, 10: 197}
for d_ in DELTAS: assert round(PL[(PL.variance_source == "F1 - CDR-RO") & (PL.rule == "ci_excl0") & (PL.delta_pp == d_)].sessions_80pct.iloc[0]) == shp[d_]

# power of the sizes tabulated so far (104 = present study; 197 / 401 / 786 = shipped requirements for +10 / +7 / +5 pp)
rows = []
for ns in [104, 197, 401, 786]:
    for s in SOURCES:
        k = KC.loc[s]
        for d_ in DELTAS:
            row = dict(n_sessions=ns, n_fruits=ns / SESS_PER_FRUIT, variance_source=f"{s} - CDR-RO", delta_pp=d_, halfwidth_pp=k.c_halfwidth / np.sqrt(ns / SESS_PER_FRUIT))
            row.update({f"power_{rule}": float(power_model(rule, d_, ns / SESS_PER_FRUIT, k.c_halfwidth, k.c_perm05, k.c_perm025)) for rule in RULES}); rows.append(row)
pd.DataFrame(rows).to_csv(f"{OUT}/power_at_tabulated_sizes.csv", index=False)

# the shipped simulation against this one (F1 source, rule of the shipped simulation), where the sizes coincide
pa = pd.read_csv(f"{SHIPPED}/power_analysis.csv"); rows = []
for d_ in DELTAS:
    for _, r in pa[pa[f"power_{d_}pp_sim"].notna()].iterrows():
        g = SIM[(SIM.variance_source == "F1 - CDR-RO") & (SIM.delta_target_pp == d_) & (np.abs(SIM.n_sessions - r.n_sessions) < 2)]
        if len(g):
            g = g.iloc[0]; rows.append(dict(n_sessions=int(r.n_sessions), delta_pp=d_, shipped_power_sim_200rep=r[f"power_{d_}pp_sim"], shipped_power_analytic=r[f"power_{d_}pp"],
                                            new_power_sim_ci_excl0_gain3=g.power_sim_ci_excl0_gain3, new_lo=g.power_sim_ci_excl0_gain3_lo, new_hi=g.power_sim_ci_excl0_gain3_hi,
                                            new_power_sim_ci_excl0=g.power_sim_ci_excl0, new_power_sim_complete=g.power_sim_complete))
pd.DataFrame(rows).to_csv(f"{OUT}/shipped_vs_new_simulation.csv", index=False)
json.dump(dict(population_sessions=len(pop), fruits=F, replicates_per_cell=R_SIM, fracs_simulated=FRACS_SIM, n_boot=N_BOOT, n_perm=N_PERM, seed0=SEED0,
               F1_scaling_rows_max_abs_diff_vs_shipped=scal_diff, sessions_per_fruit=SESS_PER_FRUIT,
               defaults_used=(R_SIM == 1000 and FRACS_SIM == [1, 1.5, 2, 3, 4, 6, 8, 10, 12])), open(f"{OUT}/run_info.json", "w"), indent=1)
print(PL[["variance_source", "rule", "delta_pp", "sessions_80pct", "sessions_80pct_c_lo", "sessions_80pct_c_hi", "sim_sessions_80pct", "sim_sessions_80pct_lo",
          "sim_sessions_80pct_hi", "binding_condition_at_n80"]].round(1).to_string(index=False))
print(f"done {time.time() - t0:.0f}s")
