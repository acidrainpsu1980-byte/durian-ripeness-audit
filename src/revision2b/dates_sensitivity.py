"""Revision 2b (docs/ANALYSIS_PLAN_revision2b.md, tag prereg-revision2b): sensitivity of the sensor-free controls and of the
"sensor beyond timing" contrasts to the harvest dates of 13 sessions of 24 September 2025 (depositors' reply, 10 Dec 2026).

Variants: D0 shipped (268 sessions); D1 days = 1 for nine fruits with a default harvest date, four fallen-fruit sessions
removed (264); D2 all 13 sessions removed (255). Models, partitions, inner tuning and sensor probabilities exactly as
src/revision1b/b1_metadata.py and b2_beyond_timing.py (sensor_probs below is copied verbatim from b2_beyond_timing.py);
removed sessions are left out of training and scoring of every metadata model and stacker. No sensor model is refitted.
Outputs: results/revision2b/dates_sensitivity/{controls, beyond_timing_contrasts, procedure_minus_control,
within_date_contrasts, checks}.csv, predictions.parquet
usage (repo root): OMP_NUM_THREADS=4 DURIAN_INTERMEDIATE=intermediate_common python src/revision2b/dates_sensitivity.py
test: DS_VARIANTS=D0 DS_PARTS=p0 (fits only, D0 identity check for the listed partitions)
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "revision1b"))
import common as cm, models as md
import cands, nsel   # noqa: E402  (src/nested_selection on sys.path via common)

VARIANTS = os.environ.get("DS_VARIANTS", "D0,D1,D2").split(",")
PARTS = os.environ.get("DS_PARTS", ",".join(cm.PARTS)).split(",")
FULL = PARTS == cm.PARTS and VARIANTS == ["D0", "D1", "D2"]
OUT = os.path.join(os.environ.get("REV2B_OUT", os.path.join(cm.ROOT, "results", "revision2b")), "dates_sensitivity"); os.makedirs(OUT, exist_ok=True)

S = cm.sessions(); y = S.y.values.astype(int); fruit = S.fruit_id.values.astype(int); sid = np.asarray(S.session_id, dtype=str); n = len(S)
assert n == 268
FOLDS = {p: cm.fold(S, p) for p in cm.PARTS}
IV = os.path.join(cm.ROOT, "intermediate_v14"); MODS = nsel.MODS
V = pd.read_parquet(os.path.join(cm.ROOT, "results", "v17", "matched_space_session_oof.parquet"))
recf = cands.load("sound")[0].file.values; KN = f"{IV}/features_sound_knocks.parquet"
PROCS = ["thermal", "multispectral", "sound", "rgb", "thermal+sound+rgb|mean", "thermal+multispectral+sound+rgb|stacking"]
SHIP = {m: f"nestedfam_{m}" for m in PROCS}
LOG = lambda P: np.log(np.clip(P, 1e-6, 1.0))
CONTROLS = ["M-date", "M-days", "M-order", "M-date+days", "T"]
SC = ["s_U", "s_R", "s_O"]

# ---------------------------------------------------------------- the 13 sessions and the variants
NINE = [148, 149, 150, 152, 169, 170, 171, 173, 175]     # no harvest date in the depositors' workbook (29 Sep is a default)
FALLEN = [155, 177, 178, 183]                             # fallen fruit collected on 29 Sep
is9 = S.fruit_id.isin(NINE).values; is4 = S.fruit_id.isin(FALLEN).values; is13 = is9 | is4
assert is9.sum() == 9 and is4.sum() == 4
assert (S.days.values[is13] == -5).all() and (S.date.values[is13] == "2025-09-24").all() and (y[is13] == 0).all()
assert (S.days.values[~is13] != -5).all()
days0 = S.days.values.astype(float); days1 = days0.copy(); days1[is9] = 1.0      # 24 Sep minus 23 Sep
VAR = {"D0": (days0, np.ones(n, bool)), "D1": (days1, ~is4), "D2": (days0, ~is13)}
SETS = {"all 268": np.ones(n, bool), "D1 set (264)": ~is4, "D2 set (255)": ~is13}
SCORE_ON = {"D0": ["all 268", "D1 set (264)", "D2 set (255)"], "D1": ["D1 set (264)"], "D2": ["D2 set (255)"]}


def meta(v):
    M = S[["date", "days", "intake", "rank"]].reset_index(drop=True).copy(); M["days"] = VAR[v][0]; return M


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


# ---------------------------------------------------------------- fits
PRED = {}        # (variant, model) -> {partition: predicted class (n,), -1 where the session is removed}
for p in PARTS:
    res, _ = sensor_probs(p); fo = FOLDS[p]
    for v in VARIANTS:
        M = meta(v); keep = VAR[v][1]
        for cw in [None, "balanced"]:
            tag = "" if cw is None else " [balanced]"
            for name in CONTROLS:
                pr = np.full(n, -1)
                for k in range(5):
                    tr, te = (fo != k) & keep, (fo == k) & keep
                    est, _ = md.fit(name, M[tr], y[tr], fruit[tr], cw); pr[te] = est.predict(M[te])
                PRED.setdefault((v, name + tag), {})[p] = pr
            for proc in PROCS:
                outer, inner = res[proc]; pr = np.full(n, -1)
                for k in range(5):
                    tr, te = (fo != k) & keep, (fo == k) & keep
                    Xtr = M[tr].copy(); Xtr[SC] = LOG(inner[k][tr]); Xte = M[te].copy(); Xte[SC] = LOG(outer[te])
                    est, _ = md.fit("T+S", Xtr, y[tr], fruit[tr], cw, extra=SC); pr[te] = est.predict(Xte)
                PRED.setdefault((v, f"T+{proc}{tag}"), {})[p] = pr
        for proc in PROCS:
            PRED.setdefault((v, f"S only: {proc}"), {})[p] = res[proc][0].argmax(1)       # shipped outer-fold predictions
    print("partition", p, flush=True)

# ---------------------------------------------------------------- check: D0 reproduces the shipped B1 and B2
chk = []
if "D0" in VARIANTS:
    B1 = pd.read_parquet(os.path.join(cm.ROOT, "results", "revision1b", "b1_metadata", "oof_predictions.parquet")); B1 = B1[B1.task == "3class"]
    B2 = pd.read_parquet(os.path.join(cm.ROOT, "results", "revision1b", "b2_beyond_timing", "oof_predictions.parquet"))
    for p in PARTS:
        for m in CONTROLS:
            g = B1[(B1.model == m) & (B1.partition == p)]
            if "class_weight" in g.columns: g = g[g.class_weight.astype(str) == "None"]
            d = int((g.set_index("session_id").loc[sid].pred.values != PRED[("D0", m)][p]).sum()); chk.append(dict(check=f"B1 {m}", partition=p, n_different=d))
        for proc in PROCS:
            g = B2[(B2.model == f"T+{proc}") & (B2.partition == p)].set_index("session_id").loc[sid]
            d = int((g[["p_Unripe", "p_Ripe", "p_Overripe"]].values.argmax(1) != PRED[("D0", f"T+{proc}")][p]).sum()); chk.append(dict(check=f"B2 T+{proc}", partition=p, n_different=d))
    C = pd.DataFrame(chk); print("D0 identity: predictions different from the shipped ones:", int(C.n_different.sum()), "in", len(C), "model-partition pairs", flush=True)
    assert C.n_different.sum() == 0, C[C.n_different > 0]
if not FULL:
    print("test mode: no tables written"); sys.exit(0)


# ---------------------------------------------------------------- scoring on a session set K
def sub(d, K): return {p: d[p][K] for p in cm.PARTS}
def fsub(K): return {p: FOLDS[p][K] for p in cm.PARTS}


def strat(pr, K, idx=None):
    """session-weighted mean over the multi-class dates of K of the within-date macro-F1 (labels present on the date)"""
    yy, pp, dd = (y[K], pr[K], S.date.values[K]) if idx is None else (y[K][idx], pr[K][idx], S.date.values[K][idx])
    v, wt = [], []
    for d in MDATES[K.tobytes()]:
        k = dd == d
        if k.sum() == 0 or len(set(yy[k])) < 2: continue
        v.append(cm.mf1(yy[k], pp[k], labels=sorted(set(yy[k])))); wt.append(k.sum())
    return float(np.average(v, weights=wt))


MDATES = {}
for K in SETS.values():
    mc = S[K].groupby("date").y.nunique(); MDATES[K.tobytes()] = sorted(mc.index[mc > 1])

rows, crow, prow, wrow = [], [], [], []
for v in VARIANTS:
    for sname in SCORE_ON[v]:
        K = SETS[sname]; yk, fk, gk = y[K], fsub(K), fruit[K]; base = dict(variant=v, scored_on=sname, n_sessions=int(K.sum()))
        for (vv, m), d in PRED.items():
            if vv != v: continue
            r = dict(base, model=m); r.update(cm.summarize(sub(d, K), yk, fk)); rows.append(r)
        for tag in ["", " [balanced]"]:
            for proc in PROCS:
                r = dict(base, procedure=proc, class_weight="balanced" if tag else "None", candidate=f"T+{proc}{tag}", reference=f"T{tag}")
                r.update(cm.contrast(sub(PRED[(v, f"T+{proc}{tag}")], K), sub(PRED[(v, f"T{tag}")], K), yk, fk, gk))
                r["wording_rule"] = cm.wording(r["d_f1_ci_lo_pp"]); crow.append(r)
        for proc in PROCS:
            for ctl in ["M-date", "M-days", "M-date+days", "T"]:
                r = dict(base, procedure=proc, control=ctl)
                r.update(cm.contrast(sub(PRED[(v, f"S only: {proc}")], K), sub(PRED[(v, ctl)], K), yk, fk, gk)); prow.append(r)
        # within-date stratified contrasts (ten-partition mean; fruit-cluster bootstrap on the primary partition)
        rng = np.random.default_rng(cm.SEED); cl = np.unique(gk); idx = {c: np.flatnonzero(gk == c) for c in cl}
        B = [np.concatenate([idx[c] for c in rng.choice(cl, len(cl), replace=True)]) for _ in range(2000)]
        pairs = [(f"T+{s}", "T") for s in PROCS] + [(f"S only: {s}", "T") for s in PROCS]
        for c_, r_ in pairs:
            dpart = np.array([strat(PRED[(v, c_)][p], K) - strat(PRED[(v, r_)][p], K) for p in cm.PARTS])
            bd = [strat(PRED[(v, c_)]["p0"], K, s) - strat(PRED[(v, r_)]["p0"], K, s) for s in B]
            wrow.append(dict(base, candidate=c_, reference=r_, n_multi_class_dates=len(MDATES[K.tobytes()]),
                             within_date_f1_candidate=float(np.mean([strat(PRED[(v, c_)][p], K) for p in cm.PARTS])),
                             within_date_f1_reference=float(np.mean([strat(PRED[(v, r_)][p], K) for p in cm.PARTS])),
                             ten_mean_d_pp=100 * dpart.mean(), partitions_favouring_candidate=int((dpart > 0).sum()),
                             primary_d_pp=100 * dpart[0], primary_boot_ci_lo_pp=100 * np.percentile(bd, 2.5), primary_boot_ci_hi_pp=100 * np.percentile(bd, 97.5)))
        print("scored", v, sname, flush=True)

# D0 on all 268 must equal the shipped B2 contrasts
SH = pd.read_csv(os.path.join(cm.ROOT, "results", "revision1b", "b2_beyond_timing", "contrasts.csv"))
CR = pd.DataFrame(crow); mine = CR[(CR.variant == "D0") & (CR.scored_on == "all 268")].reset_index(drop=True)
num = ["d_f1_pp", "d_f1_ci_lo_pp", "d_f1_ci_hi_pp", "d_acc_pp", "primary_boot_d_f1_lo_pp", "primary_boot_d_f1_hi_pp"]
assert list(mine.candidate) == list(SH.candidate)
mx = float(np.abs(mine[num].values - SH[num].values).max()); chk.append(dict(check="B2 contrasts.csv (max abs difference)", partition="all", n_different=mx))
assert mx <= 1e-9, mx
pd.DataFrame(rows).to_csv(f"{OUT}/controls.csv", index=False)
CR.to_csv(f"{OUT}/beyond_timing_contrasts.csv", index=False)
pd.DataFrame(prow).to_csv(f"{OUT}/procedure_minus_control.csv", index=False)
pd.DataFrame(wrow).to_csv(f"{OUT}/within_date_contrasts.csv", index=False)
pd.DataFrame(chk).to_csv(f"{OUT}/checks.csv", index=False)
pd.concat([pd.DataFrame(dict(variant=v, model=m, partition=p, session_id=sid, outer_fold=FOLDS[p], y=y, pred=d[p], removed=d[p] < 0))
           for (v, m), d in PRED.items() for p in cm.PARTS], ignore_index=True).to_parquet(f"{OUT}/predictions.parquet", index=False)
print(CR[CR.class_weight == "None"][["variant", "scored_on", "candidate", "d_f1_pp", "d_f1_ci_lo_pp", "d_f1_ci_hi_pp", "partitions_favouring_candidate", "wording_rule"]].round(2).to_string())
print("written", OUT)
