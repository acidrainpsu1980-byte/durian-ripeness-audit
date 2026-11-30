"""Revision 1, RA1 (docs/ANALYSIS_PLAN_revision1.md): tables of the anchor-window sensitivity analysis.

usage (repo root): python src/revision1/anchor_window/summarize.py [DIR]        DIR default results/revision1/anchor_window
Reads   results/ (registered, v2.3.2), DIR/W0 and DIR/W1 (run_window.sh outputs) and DIR/host_fits/W0, W1 (host_fit.sh outputs)
Writes  DIR/anchor_sessions_W1.csv            the W1 anchor table: every session with status intake | endpoint | uncertain, batch, W0 anchor flag
        DIR/uncertain_sessions.csv            the sessions captured before the logged harvest date
        DIR/anchor_counts.csv                 anchors per batch under W0 and W1 (sessions, captures per sensor, knock recordings and knocks)
        DIR/endpoint_populations.csv          the 106- and 104-session endpoint populations under W0 and W1 (identity checked)
        DIR/cdr_ro_by_window.csv              the capture-day reference CDR-RO on both populations
        DIR/primary_contrasts_by_window.csv   every round's primary contrasts: registered, W0 and W1, with the registered decision
        DIR/wording_conditions_by_window.csv  wording conditions of rounds 4-7 and the beneficial flags
        DIR/scores_by_window.csv              every score row of rounds 1-7 under registered / W0 / W1
        DIR/probability_diff_by_arm.csv       max |difference| of session probabilities (or scores) per arm: W1 vs W0, W0 vs registered
        DIR/arm_dependence.csv                per arm family: whether and how it reads the anchor set (code evidence with line numbers),
                                              how it was rerun, and the observed W1-vs-W0 change
        DIR/wording_rule.json                 the plan's wording rule applied to the numbers above
No model is fitted here.
"""
import os, sys, json, re, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, "..", "..")
for p in [os.path.join(SRC, "anchor_physics"), os.path.join(SRC, "foundation"), SRC, os.path.join(SRC, "label_sensitivity"), os.path.join(SRC, "nested_selection")]:
    sys.path.insert(0, p)
import anchor_window as aw
D = sys.argv[1] if len(sys.argv) > 1 else "results/revision1/anchor_window"
DIRS = {"registered": "results", "W0": f"{D}/W0", "W1": f"{D}/W1"}
rdir = lambda w, r: os.path.join(DIRS[w], "v21" if r == 1 else f"round{r}")
B = ["Immature", "Mature", "Overmature"]; PC = ["p_Unripe", "p_Ripe", "p_Overripe"]

# ------------------------------------------------------------------ 1. anchor table, uncertain sessions, counts
S = pd.read_csv("audit/sessions.csv"); fb = pd.read_csv("data/durian_mm_capture_folds.csv").groupby("fruit_id").Maturity_Stage.first()
A0 = aw.read(f"{DIRS['W0']}/v21/anchor_sessions.csv"); A1 = aw.read(f"{DIRS['W1']}/v21/anchor_sessions.csv")
AR = aw.read("results/v21/anchor_sessions.csv")
assert (A0.session_id.values == A1.session_id.values).all() and (A0.session_id.values == S.session_id.values).all()
assert (A0.anchor.values == AR.anchor.values).all(), "W0 anchors differ from the registered table"
T1 = A1[["session_id", "fruit_id", "date", "days_from_recorded_harvest", "in_evaluation_268", "label_common", "status"]].copy()
T1.insert(2, "batch", T1.fruit_id.map(fb).values); T1["anchor_W0"] = A0.anchor.values; T1["anchor_W1"] = A1.anchor.values
T1["n_sessions_of_fruit"] = T1.groupby("fruit_id").session_id.transform("size")
T1["first_session_of_fruit"] = pd.to_datetime(T1.date) == pd.to_datetime(T1.date).groupby(T1.fruit_id).transform("min")
assert T1.batch.notna().all()
T1.to_csv(f"{D}/anchor_sessions_W1.csv", index=False)
U = T1[T1.status == "uncertain"].merge(S[["session_id", "label_basis", "Actual_Ripening_Status", "Actual_Ripening_Days", "Actual_Days_Capsule_Splitting",
                                          "n_thermal", "n_multispectral", "n_sound", "n_rgb", "sound_session_evidence"]], on="session_id")
man = pd.read_csv("data/sound_recording_manifest.csv"); kn = pd.read_parquet("intermediate_v14/features_sound_knocks.parquet")[["file"]]
excl = set(open("data/sound_exclude_wrong_session.txt").read().split())
vman = man[~man.file.isin(excl) & man.file.isin(set(kn.file))]                      # verified recordings with knocks
kc = kn.file.value_counts()
U["verified_knock_recordings"] = U.session_id.map(vman.groupby("session_id").size()).fillna(0).astype(int)
U["verified_knocks"] = U.session_id.map(vman.assign(k=vman.file.map(kc)).groupby("session_id").k.sum()).fillna(0).astype(int)
U.to_csv(f"{D}/uncertain_sessions.csv", index=False)

rows = []
cap = S.set_index("session_id")[["n_thermal", "n_multispectral", "n_sound", "n_rgb"]]
for scope, m in [("all 315 sessions", np.ones(len(T1), bool)), ("268 evaluation sessions (four sensors)", T1.in_evaluation_268.astype(bool).values)]:
    for b in B + ["all"]:
        k = m & ((T1.batch.values == b) if b != "all" else True); t = T1[k]
        r = dict(scope=scope, batch=b, sessions=int(k.sum()), anchors_W0=int(t.anchor_W0.sum()), intake_W1=int((t.status == "intake").sum()),
                 uncertain_W1=int((t.status == "uncertain").sum()), endpoints_W0_complement=int((~t.anchor_W0).sum()), endpoints_W1=int((t.status == "endpoint").sum()),
                 anchor_fruits_W0=int(t[t.anchor_W0].fruit_id.nunique()), intake_fruits_W1=int(t[t.status == "intake"].fruit_id.nunique()))
        for w, col in [("W0", "anchor_W0"), ("W1", "anchor_W1")]:
            a = t[t[col]].session_id
            for c in ["n_thermal", "n_multispectral", "n_rgb"]: r[f"anchor_captures_{c[2:]}_{w}"] = int(cap.loc[a, c].sum())
            vm = vman[vman.session_id.isin(set(a))]; r[f"anchor_knock_recordings_{w}"] = int(len(vm)); r[f"anchor_knocks_{w}"] = int(vm.file.map(kc).sum())
        rows.append(r)
AC = pd.DataFrame(rows); AC.to_csv(f"{D}/anchor_counts.csv", index=False)
for w in ["W0", "W1"]:                                                             # the anchor-recording files used by the knock CNNs
    n = len(open(f"{DIRS[w]}/v21/anchor_recordings.txt").read().split())
    assert n == int(man.session_id.isin(set(T1.session_id[T1[f'anchor_{w}']])).sum()), w

# ------------------------------------------------------------------ 2. endpoint populations (106 and 104)
ST = pd.read_csv("results/session_table.csv", low_memory=False); ST = ST[ST.n_modalities == 4].sort_values("session_id").set_index("session_id")
import round4 as r4, round5 as r5
pops = {}
for w, A in [("W0", A0), ("W1", A1)]:
    Ai = A.set_index("session_id"); pops[(w, 106)] = sorted(ST.index[Ai.loc[ST.index, "endpoint"].values])
    r4.V21 = r5.V21 = f"{DIRS[w]}/v21"; pops[(w, 104)] = list(r5.context()[3])
rows = []
for n in [106, 104]:
    same = pops[("W0", n)] == pops[("W1", n)]
    for w in ["W0", "W1"]:
        p = pops[(w, n)]; y = ST.loc[p, "y"].astype(int).values; bt = ST.loc[p, "Maturity_Stage"].values
        for b in B + ["all"]:
            k = (bt == b) if b != "all" else np.ones(len(p), bool)
            rows.append(dict(population=n, window=w, batch=b, sessions=int(k.sum()), fruits=int(ST.loc[np.asarray(p)[k], "fruit_id"].nunique()),
                             unripe=int((y[k] == 0).sum()), ripe=int((y[k] == 1).sum()), overripe=int((y[k] == 2).sum()),
                             identical_session_set_W0_W1=same, uncertain_sessions_inside=int(len(set(np.asarray(p)[k]) & set(U.session_id)))))
EP = pd.DataFrame(rows); EP.to_csv(f"{D}/endpoint_populations.csv", index=False)

# ------------------------------------------------------------------ 3. CDR-RO on both populations (gated round-1 M0 knock CNN)
def f1ro(y, p):
    f = []
    for c in [1, 2]:
        den = (p == c).sum() + (y == c).sum(); f.append(2 * ((p == c) & (y == c)).sum() / den if den else 0.0)
    return float(np.mean(f))


def boot_ci(y, p, fruit, nb=2000, seed=42):                                        # fruit-cluster percentile bootstrap, as evaluate.paired
    fr = np.unique(fruit); idx = {f: np.flatnonzero(fruit == f) for f in fr}; rng = np.random.default_rng(seed); bs = []
    for _ in range(nb):
        s = np.concatenate([idx[f] for f in fr[rng.integers(0, len(fr), len(fr))]]); bs.append(f1ro(y[s], p[s]))
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


rows = []
for w in ["registered", "W0", "W1"]:
    L = pd.read_parquet(f"{DIRS[w]}/v21/lobo_cnn_sessions.parquet"); M0 = L[L.variant == "M0"].set_index("session_id")
    for n in [106, 104]:
        p_ = pops[("W1" if w == "W1" else "W0", n)]; y = ST.loc[p_, "y"].astype(int).values; fruit = ST.loc[p_, "fruit_id"].astype(int).values
        pr = 1 + M0.loc[p_, ["p_Ripe", "p_Overripe"]].values.argmax(1); lo, hi = boot_ci(y, pr, fruit)
        rows.append(dict(window=w, population=n, macro_f1_RO=f1ro(y, pr), ci_lo=lo, ci_hi=hi, accuracy=float((pr == y).mean())))
# illustration of the complement trap (NOT an analysis variant): if `~anchor` were kept as the endpoint set under W1, the 13 uncertain
# sessions (all labelled Unripe) would be scored as endpoints, where every gated rule answers Ripe or Overripe
naive = sorted(ST.index[~A1.set_index("session_id").loc[ST.index, "anchor"].values]); yn = ST.loc[naive, "y"].astype(int).values
M0 = pd.read_parquet(f"{DIRS['W1']}/v21/lobo_cnn_sessions.parquet").query("variant == 'M0'").set_index("session_id")
prn = 1 + M0.loc[naive, ["p_Ripe", "p_Overripe"]].values.argmax(1); lo, hi = boot_ci(yn, prn, ST.loc[naive, "fruit_id"].astype(int).values)
rows.append(dict(window="W1 with endpoints = not anchor (complement trap; illustration only, not used)", population=len(naive), macro_f1_RO=f1ro(yn, prn),
                 ci_lo=lo, ci_hi=hi, accuracy=float((prn == yn).mean())))
CD = pd.DataFrame(rows); CD.to_csv(f"{D}/cdr_ro_by_window.csv", index=False)

# ------------------------------------------------------------------ 4. primary contrasts and decisions
PRIM = [(1, "primary_contrasts.csv", "beneficial", "candidate M1 beneficial: d >= 5 pp, CI lower > 0, Holm p < 0.05, within-batch drop <= 2 pp"),
        (2, "primary_contrasts.csv", "beneficial_vs_CDR_RO", "procedure beneficial vs CDR-RO: d >= 3 pp, CI lower > 0, Holm p < 0.05 (R2-1)"),
        (3, "primary_contrasts.csv", "beneficial_vs_CDR_RO", "procedure beneficial vs CDR-RO: d >= 3 pp, CI lower > 0, Holm p < 0.05 (R3-1)"),
        (4, "primary_contrasts.csv", "K4_beneficial", "K4 beneficial: both P1 and P2 with d >= 3 pp, CI lower > 0, Holm p < 0.05"),
        (5, "primary_contrasts.csv", "beneficial", "beneficial: d >= 3 pp, CI lower > 0, Holm p < 0.05"),
        (6, "primary_contrast.csv", "beneficial", "R6 beneficial: d >= 3 pp, CI lower > 0, p < 0.05"),
        (7, "primary_contrast.csv", "beneficial", "R7 beneficial: d >= 3 pp, CI lower > 0, p < 0.05")]
rows = []
for r, fn, dec, rule in PRIM:
    P = {w: pd.read_csv(os.path.join(rdir(w, r), fn)).set_index("contrast") for w in DIRS}
    for cname in P["registered"].index:
        row = dict(round=r, contrast=cname, candidate=P["registered"].loc[cname, "candidate"], reference=P["registered"].loc[cname, "reference"], decision_rule=rule)
        for w in DIRS:
            x = P[w].loc[cname]
            row.update({f"d_f1_pp_{w}": x.d_f1_pp, f"ci_lo_{w}": x.ci_f1_lo_pp, f"ci_hi_{w}": x.ci_f1_hi_pp, f"p_holm_{w}": x.p_holm,
                        f"sessions_changed_{w}": int(x.sessions_changed), f"decision_{w}": bool(x[dec])})
            if "meets_rule" in x.index: row[f"meets_rule_{w}"] = bool(x.meets_rule)
            if "wb_drop_pp" in x.index: row[f"wb_drop_pp_{w}"] = x.wb_drop_pp
        row["delta_W1_minus_W0_pp"] = row["d_f1_pp_W1"] - row["d_f1_pp_W0"]; row["delta_W0_minus_registered_pp"] = row["d_f1_pp_W0"] - row["d_f1_pp_registered"]
        row["delta_W1_minus_registered_pp"] = row["d_f1_pp_W1"] - row["d_f1_pp_registered"]
        row["decision_changed_W1_vs_W0"] = row["decision_W1"] != row["decision_W0"]; row["decision_changed_W1_vs_registered"] = row["decision_W1"] != row["decision_registered"]
        rows.append(row)
PR = pd.DataFrame(rows); PR.to_csv(f"{D}/primary_contrasts_by_window.csv", index=False)

# ------------------------------------------------------------------ 5. wording conditions (rounds 4-7)
rows = []
for w in DIRS:
    j4 = json.load(open(f"{rdir(w, 4)}/audit_and_cost.json")); rows.append(dict(window=w, round=4, condition="fruit_specific_condition_met", value=bool(j4["fruit_specific_condition_met"])))
    for r in [5, 6, 7]:
        j = json.load(open(f"{rdir(w, r)}/audit.json"))
        for k, v in j["wording_conditions"].items(): rows.append(dict(window=w, round=r, condition=k, value=bool(v)))
        if "primary_beneficial" in j: rows.append(dict(window=w, round=r, condition="primary_beneficial", value=bool(j["primary_beneficial"])))
WC = pd.DataFrame(rows).pivot_table(index=["round", "condition"], columns="window", values="value", aggfunc="first")[list(DIRS)].reset_index()
WC["changed_W1_vs_W0"] = WC.W1 != WC.W0; WC["changed_W1_vs_registered"] = WC.W1 != WC.registered; WC.to_csv(f"{D}/wording_conditions_by_window.csv", index=False)

# ------------------------------------------------------------------ 6. every score row, by window
KEYS = {1: ["model", "variant", "scope", "batch"], 2: ["rule", "batch"], 3: ["rule", "batch"], 4: ["split", "model", "batch"], 5: ["split", "model", "batch"],
        6: ["split", "model", "batch"], 7: ["split", "model", "batch"]}
arm_of = {1: lambda d: d.model + "/" + d.variant, 2: lambda d: d.rule, 3: lambda d: d.rule, 4: lambda d: d.split + ":" + d.model, 5: lambda d: d.split + ":" + d.model,
          6: lambda d: d.split + ":" + d.model, 7: lambda d: d.split + ":" + d.model}
out = []
for r in range(1, 8):
    X = None
    for w in DIRS:
        d = pd.read_csv(os.path.join(rdir(w, r), "scores.csv"))
        ro = d.macro_f1_RO if "macro_f1_RO" in d else pd.Series(np.nan, index=d.index); m3 = d.macro_f1 if "macro_f1" in d else pd.Series(np.nan, index=d.index)
        d["metric"] = np.where(ro.notna(), "macro_f1_RO", "macro_f1"); d["value"] = ro.fillna(m3)      # endpoint rows: Ripe/Overripe macro-F1; all-session rows: 3-class macro-F1
        d = d.assign(arm=arm_of[r](d))[KEYS[r] + ["arm", "metric", "n", "value"]].rename(columns={"value": f"value_{w}", "n": f"n_{w}"})
        X = d if X is None else X.merge(d, on=KEYS[r] + ["arm", "metric"], how="outer")
    for k in ["model", "variant", "scope", "rule", "split"]:
        if k not in X: X[k] = ""
    X.insert(0, "round", r); out.append(X)
SCO = pd.concat(out, ignore_index=True)
SCO["delta_W1_minus_W0_pp"] = 100 * (SCO.value_W1 - SCO.value_W0); SCO["delta_W0_minus_registered_pp"] = 100 * (SCO.value_W0 - SCO.value_registered)
SCO = SCO[["round", "arm", "model", "variant", "rule", "split", "scope", "batch", "metric", "n_registered", "n_W0", "n_W1", "value_registered", "value_W0", "value_W1",
           "delta_W1_minus_W0_pp", "delta_W0_minus_registered_pp"]]
SCO.to_csv(f"{D}/scores_by_window.csv", index=False)

# ------------------------------------------------------------------ 7. session-probability differences per arm
def tab_diff(fa, fb_, keys, vals, src, sel=None):
    """max |a - b| per arm between two session tables joined on session_id (+ keys); rows present in only one table are counted"""
    rd = lambda f: pd.read_parquet(f)
    a, b = rd(fa), rd(fb_)
    if sel is not None: a, b = sel(a), sel(b)
    m = a.merge(b, on=["session_id"] + keys, how="outer", suffixes=("_a", "_b"), indicator=True); res = []
    for k, g in m.groupby(keys, sort=True):
        both = g[g._merge == "both"]; dv = np.abs(both[[v + "_a" for v in vals]].values - both[[v + "_b" for v in vals]].values)
        res.append(dict(source=src, arm="|".join(map(str, k if isinstance(k, tuple) else (k,))), rows_compared=len(both), rows_only_in_first=int((g._merge == "left_only").sum()),
                        rows_only_in_second=int((g._merge == "right_only").sum()), max_abs_diff=float(dv.max()) if len(both) else np.nan))
    return res


def npy_diff(da, db, src):
    res = []
    for f in sorted(glob.glob(f"{da}/**/*.npy", recursive=True)):
        g = os.path.join(db, os.path.relpath(f, da)); x = np.load(f); y = np.load(g); fx = np.isfinite(x).all(1); fy = np.isfinite(y).all(1)
        res.append(dict(source=src, arm=os.path.relpath(f, da)[:-4], rows_compared=int((fx & fy).sum()), rows_only_in_first=int((fx & ~fy).sum()),
                        rows_only_in_second=int((~fx & fy).sum()), max_abs_diff=float(np.abs(x[fx & fy] - y[fx & fy]).max()) if (fx & fy).any() else np.nan))
    return res


def all_diffs(wa, wb):
    v = lambda w, f: os.path.join(DIRS[w], f); R = []
    hv = lambda w, f: os.path.join("results" if w == "registered" else f"{D}/host_fits/{w}", f)      # knock-level outputs of the fits
    for f in ["lobo_classical_sessions", "lobo_cnn_sessions", "lobo_baselines_sessions"]:
        R += tab_diff(v(wa, f"v21/{f}.parquet"), v(wb, f"v21/{f}.parquet"), ["model", "variant"], PC, f"round1 {f}")
    for m in ["physics", "thermal", "rgb"]:
        R += tab_diff(v(wa, f"v21/within_batch_{m}.parquet"), v(wb, f"v21/within_batch_{m}.parquet"), ["model", "variant"], PC, "round1 within_batch",
                      sel=lambda d: d.assign(session_id=d.session_id + "@" + d.partition))
    for m in ["M0", "M1", "M1_outer", "M2"]:
        R += [dict(x, arm=f"{m}/{x['arm']}") for x in npy_diff(hv(wa, f"v21/cnn/{m}"), hv(wb, f"v21/cnn/{m}"), "round1 knock CNN (knock probabilities)")]
    R += tab_diff(v(wa, "round2/cnn_sessions.parquet"), v(wb, "round2/cnn_sessions.parquet"), ["base", "train", "test"], PC, "round2 cnn_sessions (AdaBN)")
    R += tab_diff(v(wa, "round2/inner_classical_sessions.parquet"), v(wb, "round2/inner_classical_sessions.parquet"), ["model", "train", "test"], PC, "round2 inner_classical")
    R += npy_diff(hv(wa, "round4/cnn"), hv(wb, "round4/cnn"), "round4 knock CNN (knock probabilities)")
    R += tab_diff(v(wa, "round4/classical_sessions.parquet"), v(wb, "round4/classical_sessions.parquet"), ["model", "split"], ["p_Ripe", "p_Overripe"], "round4 classical")
    R += tab_diff(v(wa, "round5/probe_sessions.parquet"), v(wb, "round5/probe_sessions.parquet"), ["model", "split"], ["p_Ripe", "p_Overripe"], "round5 probes")
    s6 = lambda d: d.assign(session_id=d.session_id + "@" + d.held_out.astype(str))
    R += tab_diff(v(wa, "round6/probe_sessions_with_intake.parquet"), v(wb, "round6/probe_sessions_with_intake.parquet"), ["model", "split", "role"],
                  ["p_Ripe", "p_Overripe"], "round6 probes with intake rows", sel=s6)
    R += tab_diff(v(wa, "round7/rta_sessions.parquet"), v(wb, "round7/rta_sessions.parquet"), ["model", "split", "role"], ["score", "threshold"], "round7 RtA scores and thresholds", sel=s6)
    return pd.DataFrame(R)


PD1 = all_diffs("W0", "W1").assign(comparison="W1 vs W0"); PD0 = all_diffs("registered", "W0").assign(comparison="W0 vs registered")
PDF = pd.concat([PD1, PD0], ignore_index=True); PDF.to_csv(f"{D}/probability_diff_by_arm.csv", index=False)

# ------------------------------------------------------------------ 8. arm dependence trace (code evidence checked against the source)
exec(open(os.path.join(HERE, "arm_trace.py")).read())           # defines TRACE: list of dicts (round, arm, reads_anchor_set, how, evidence, rerun, prob, score)


def locate(ev):
    out = []
    for f, snip in ev:
        L = open(f).read().split("\n"); hit = [i + 1 for i, l in enumerate(L) if snip in l]
        assert hit, f"evidence not found: {f}: {snip}"; out.append(f"{f}:{hit[0]} `{snip.strip()}`")
    return " ; ".join(out)


rows = []
for t in TRACE:
    pm = PD1[[any(re.fullmatch(s, x.source) and re.fullmatch(a, x.arm) for s, a in t["prob"]) for x in PD1.itertuples()]] if t["prob"] else PD1.iloc[:0]
    p0 = PD0[[any(re.fullmatch(s, x.source) and re.fullmatch(a, x.arm) for s, a in t["prob"]) for x in PD0.itertuples()]] if t["prob"] else PD0.iloc[:0]
    sm = SCO[[any(x.round == r and re.fullmatch(a, x.arm) for r, a in t["score"]) for x in SCO.itertuples()]] if t["score"] else SCO.iloc[:0]
    sm = sm[sm.batch.isin(["pooled"]) & sm.scope.isin(["", "endpoint"])] if len(sm) else sm
    assert (not t["prob"] or len(pm)) and (not t["score"] or len(sm)), ("trace row matches nothing", t["arm"])
    rows.append(dict(round=t["round"], arm=t["arm"], reads_anchor_set=t["reads"], how=t["how"], code_evidence=locate(t["evidence"]), rerun=t["rerun"],
                     prob_tables_compared=len(pm), max_abs_prob_diff_W1_vs_W0=float(pm.max_abs_diff.max()) if len(pm) else np.nan,
                     rows_lost_or_gained_W1_vs_W0=int(pm.rows_only_in_first.sum() + pm.rows_only_in_second.sum()) if len(pm) else 0,
                     max_abs_prob_diff_W0_vs_registered=float(p0.max_abs_diff.max()) if len(p0) else np.nan,
                     pooled_endpoint_score_rows=len(sm), max_abs_pooled_score_change_W1_vs_W0_pp=float(sm.delta_W1_minus_W0_pp.abs().max()) if len(sm) else np.nan,
                     max_abs_pooled_score_change_W0_vs_registered_pp=float(sm.delta_W0_minus_registered_pp.abs().max()) if len(sm) else np.nan))
TR = pd.DataFrame(rows)
# arms that do not read an anchor statistic must be identical under W0 and W1: probabilities within 1e-9, pooled endpoint scores exactly
ident = np.array([t["identical"] for t in TRACE])
TOL = 1e-9                                         # the plan's tolerance for an exact reproduction (floating-point summation order only)
bad = TR[ident & ((TR.max_abs_prob_diff_W1_vs_W0.fillna(0) > TOL) | (TR.max_abs_pooled_score_change_W1_vs_W0_pp.fillna(0).abs() > 0))]
assert not len(bad), bad[["round", "arm", "max_abs_prob_diff_W1_vs_W0", "max_abs_pooled_score_change_W1_vs_W0_pp"]].to_string()
TR.insert(4, "expected_identical_under_W1", ident); TR.to_csv(f"{D}/arm_dependence.csv", index=False)
# every script that reads the anchor table (anything else in the package cannot depend on the window)
readers = sorted(f for f in glob.glob("src/**/*.py", recursive=True) if "revision1" not in f and re.search(r"anchor_sessions\.csv|anchor_recordings\.txt|CNN_ANCHOR_FILE", open(f).read()))
# A1ft: training / test knock index sets under both windows
ja, jb = (json.load(open(f"{D}/host_fits/{w}/round5/a1ft_index_sets.json")) for w in ["W0", "W1"])
a1ft_same = ja["jobs"] == jb["jobs"]
# batch decodability on intake units (rounds 5 and 7)
bd = []
for w in DIRS:
    d5 = pd.read_csv(f"{rdir(w, 5)}/batch_decodability.csv").assign(round=5, step=""); d7 = pd.read_csv(f"{rdir(w, 7)}/batch_decodability_centred.csv").assign(round=7)
    bd.append(pd.concat([d5, d7], ignore_index=True).assign(window=w))
BD = pd.concat(bd, ignore_index=True).pivot_table(index=["round", "embedding", "step"], columns="window", values=["n_units", "n_fruits", "balanced_accuracy_batch"], aggfunc="first")
BD.columns = [f"{a}_{b}" for a, b in BD.columns]; BD = BD.reset_index(); BD["delta_W1_minus_W0"] = BD.balanced_accuracy_batch_W1 - BD.balanced_accuracy_batch_W0
BD.to_csv(f"{D}/batch_decodability_by_window.csv", index=False)

# ------------------------------------------------------------------ 9. wording rule (plan RA1)
maxmove = float(PR.delta_W1_minus_W0_pp.abs().max()); n_dec = int(PR.decision_changed_W1_vs_W0.sum()); n_word = int(WC.changed_W1_vs_W0.sum())
moved = PR[PR.delta_W1_minus_W0_pp.abs() >= 1][["round", "contrast", "d_f1_pp_registered", "d_f1_pp_W0", "d_f1_pp_W1", "delta_W1_minus_W0_pp"]]
WR = {"rule": "'Unchanged' is written only if no registered decision changes and every primary contrast moves by less than 1 pp (W1 against W0, same code, same platform, same run)",
      "registered_decisions_changed_W1_vs_W0": n_dec, "registered_decisions_changed_W1_vs_registered": int(PR.decision_changed_W1_vs_registered.sum()),
      "max_abs_move_of_a_primary_contrast_W1_vs_W0_pp": maxmove, "primary_contrasts_moving_1pp_or_more": moved.round(3).to_dict(orient="records"),
      "wording_conditions_changed_W1_vs_W0": WC[WC.changed_W1_vs_W0][["round", "condition", "W0", "W1"]].to_dict(orient="records"),
      "unchanged_may_be_written": bool(n_dec == 0 and maxmove < 1.0),
      "endpoint_populations_identical": bool(EP.identical_session_set_W0_W1.all()), "uncertain_sessions": int(len(U)),
      "anchors_W0_all_sessions": int(T1.anchor_W0.sum()), "intake_W1_all_sessions": int(T1.anchor_W1.sum()),
      "scripts_reading_the_anchor_table": readers, "a1ft_index_sets_identical_W0_W1": bool(a1ft_same),
      "arms_expected_identical_and_found_identical": int(ident.sum()), "arm_families_traced": int(len(TR))}
json.dump(WR, open(f"{D}/wording_rule.json", "w"), indent=1)
print(json.dumps(WR, indent=1))
