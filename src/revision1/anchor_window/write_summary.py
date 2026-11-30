"""Revision 1, RA1: write RESULTS_SUMMARY.md from the tables of summarize.py and seed_control.py (every number is read from a table).
usage (repo root): python src/revision1/anchor_window/write_summary.py [DIR]     DIR default results/revision1/anchor_window
"""
import os, sys, json
import numpy as np, pandas as pd
D = sys.argv[1] if len(sys.argv) > 1 else "results/revision1/anchor_window"
rd = lambda f: pd.read_csv(f"{D}/{f}")
AC, EP, CD, PR, WC, SCO, TR, PDF, BD, U = (rd(f) for f in ["anchor_counts.csv", "endpoint_populations.csv", "cdr_ro_by_window.csv", "primary_contrasts_by_window.csv",
                                                           "wording_conditions_by_window.csv", "scores_by_window.csv", "arm_dependence.csv", "probability_diff_by_arm.csv",
                                                           "batch_decodability_by_window.csv", "uncertain_sessions.csv"])
WR = json.load(open(f"{D}/wording_rule.json")); C = f"{D}/controls"
J = lambda f: json.load(open(f"{C}/{f}"))


def md(df, floatfmt=None):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]): df[c] = df[c].map(lambda v: "" if pd.isna(v) else (floatfmt or "{:.2f}").format(v))
    df = df.astype(str)
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "|".join(["---"] * len(df.columns)) + "|"] + ["| " + " | ".join(r) + " |" for r in df.values])


ci = lambda d, lo, hi: f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"
L = []; A = L.append
A("# RA1 — temporal window of the intake anchor (Reviewer 4, comment 1): results\n")
A("Analysis plan: `docs/ANALYSIS_PLAN_revision1.md`, section RA1 (tag `prereg-revision1`, commit bac094e). Post hoc sensitivity analysis; "
  "the registered results of rounds 1–7 (v2.3.2, `results/`) are not replaced. Deviations: `DEVIATIONS.md` in this directory.\n")
A("## 1. Windows\n")
A("- **W0 (registered).** Anchor = earliest capture session of a fruit with `days_from_recorded_harvest <= 4`; no lower bound. Every other session was treated as an endpoint by complement (`~anchor`).")
A("- **W1 (intended window, sensitivity analysis).** Intake = earliest capture session with `0 <= days_from_recorded_harvest <= 4`. A session captured before the logged harvest date "
  "(`days < 0`) is **uncertain**: neither anchor nor endpoint. Every other session is an endpoint. The records were not reconciled (no independent harvest timestamp in the deposit; depositors not queried).")
A("- Switch: `DURIAN_ANCHOR_WINDOW=W0|W1` in `src/anchor_physics/prepare.py` (default W0, byte-identical anchor table). Under W1 `anchor_sessions.csv` carries a `status` column "
  "(intake / endpoint / uncertain) and every script takes its endpoint set from that status (`src/anchor_physics/anchor_window.py`) instead of the complement of the anchor set.\n")
tot = AC[(AC.scope == "all 315 sessions") & (AC.batch == "all")].iloc[0]
A("## 2. Anchor counts and the uncertain sessions\n")
A(f"All {int(tot.sessions)} sessions: {int(tot.anchors_W0)} anchors under W0, {int(tot.intake_W1)} under W1, {int(tot.uncertain_W1)} uncertain. "
  f"The {len(U)} uncertain sessions are the single sessions of {U.fruit_id.nunique()} fruits of the {', '.join(sorted(U.batch.unique()))} batch "
  f"(fruits {', '.join(map(str, U.fruit_id))}), captured {U.date.iloc[0]}, harvest logged {abs(int(U.days_from_recorded_harvest.iloc[0]))} days later; "
  f"all are in the 268-session evaluation set with common label {', '.join(sorted(U.label_common.unique()))} "
  f"(fruit-log ripening status: {', '.join(f'{k} {v}' for k, v in U.Actual_Ripening_Status.value_counts().items())}). No other batch loses an anchor.\n")
t = AC[["scope", "batch", "sessions", "anchors_W0", "intake_W1", "uncertain_W1", "endpoints_W0_complement", "endpoints_W1"]]
A(md(t)); A("")
t = AC[AC.scope == "all 315 sessions"][["batch"] + [f"anchor_{k}_{w}" for k in ["captures_thermal", "captures_multispectral", "captures_rgb", "knock_recordings", "knocks"] for w in ["W0", "W1"]]]
A("Captures behind the anchor statistics (thermal, multispectral, RGB images; verified knock recordings and knocks):\n"); A(md(t)); A("")
A("Tables: `anchor_sessions_W1.csv` (every session with its status), `uncertain_sessions.csv`, `anchor_counts.csv`.\n")
A("## 3. Endpoint populations and CDR-RO\n")
e = EP[EP.batch == "all"]
A("Checked, not assumed: the endpoint populations are the same sets of sessions under W0 and W1 "
  f"(106 sessions of rounds 1–3: identical = {bool(e[e.population == 106].identical_session_set_W0_W1.all())}; 104 sessions of rounds 4–7: identical = {bool(e[e.population == 104].identical_session_set_W0_W1.all())}); "
  f"uncertain sessions inside either population: {int(EP.uncertain_sessions_inside.sum())}.\n")
A(md(EP[EP.window == "W1"][["population", "batch", "sessions", "fruits", "ripe", "overripe"]])); A("")
A("CDR-RO (capture-day rule on the round-1 M0 knock CNN; the network does not read the anchor set and was not refitted), endpoint macro-F1 over Ripe/Overripe "
  "with a fruit-cluster percentile bootstrap interval (2,000 resamples, seed 42, computed in `summarize.py`):\n")
A(md(CD, "{:.3f}")); A("")
A("The last row is the complement trap, shown only to document it: had the 13 sessions that lose anchor status been left in `~anchor`, they would have been scored as "
  "endpoints although all carry the label Unripe. No analysis here uses that set.\n")
A("## 4. Which arms read the anchor set (code evidence) and what was rerun\n")
A("`arm_dependence.csv` lists, for every arm family of rounds 1–7, the statement that reads (or does not read) the anchor set with file and line, how it was rerun, and the observed "
  f"W1-versus-W0 change. {int(TR.expected_identical_under_W1.sum())} of {len(TR)} families do not use an anchor statistic (they read nothing, or only use the status to select rows); "
  "`summarize.py` asserts that these are identical under W0 and W1 (session probabilities within 1e-9, pooled endpoint scores exactly). "
  f"Scripts that read the anchor table at all: {', '.join('`' + os.path.basename(x) + '`' for x in WR['scripts_reading_the_anchor_table'])}.\n")
t = TR[["round", "arm", "reads_anchor_set", "rerun", "max_abs_prob_diff_W1_vs_W0", "max_abs_pooled_score_change_W1_vs_W0_pp", "max_abs_pooled_score_change_W0_vs_registered_pp"]].copy()
t.columns = ["round", "arm family", "reads anchor set", "rerun", "max abs prob. diff W1 vs W0", "max abs pooled score change W1 vs W0 (pp)", "max abs pooled score change W0 vs registered (pp)"]
for c in t.columns[4:]: t[c] = t[c].map(lambda v: "" if pd.isna(v) else (f"{v:.1e}" if 0 < abs(v) < 1e-3 else f"{v:.2f}"))
A(md(t)); A("")
A("Empty cells: no session-probability table or no pooled endpoint score exists for that family. Points worth stating explicitly:\n")
A("- **Complement trap.** Rounds 1–3 scored `~anchor`, round-2 C3 adapted BatchNorm on the knocks of `~anchor`, and round 3 ran its prior adaptation over `~anchor`. All now use the three-way status; "
  "with it, the C3 reference knocks and the round-3 endpoint sets are the same under W0 and W1. Rounds 4–7 select `non-intake sessions of fruits with a baseline`; a fruit with an uncertain-date "
  "session has no intake session and therefore no baseline, so those sets never contain an uncertain session (asserted at run time in `round4.recordings` and `paired_cnn.py`).")
A("- **Round 4 does depend on the anchor set**, unlike what the plan expected (\"check that no pair changes\"): no training knock, test knock or pair changes, but the input normalization constants of "
  "`paired_cnn.py` are computed over the endpoint *and intake* knocks of the training fruits, and the K6 donor assignment is drawn over the fruits with a baseline. All 48 round-4 networks were therefore refitted under both windows "
  "(the five LOBO fits that hold out the Overmature batch, K1–K5, are bit-identical under W0 and W1, as they must be).")
A(f"- **A1ft** (BEATs fine-tuning) was not refitted: its training and test knock index sets under W0 and W1 are identical for all 8 jobs (`host_fits/W*/round5/a1ft_index_sets.json`; identical = {WR['a1ft_index_sets_identical_W0_W1']}).")
A("- **M0, M2, M6** and every unanchored classical variant read no anchor statistic. M2 and M6 standardize on *all* verified knocks or captures of a batch, which include the uncertain-date captures; these are not anchor statistics and were left as registered.\n")
_k = PDF[(PDF.comparison == "W1 vs W0") & PDF.source.str.startswith("round4 knock CNN") & PDF.arm.str.match(r"(current|baseline|concat|paired|change)/paired_lobo_Overmature")]
assert len(_k) == 5 and (_k.max_abs_diff == 0).all(), _k
A("## 5. Primary contrasts of every round\n")
A("Difference in pooled endpoint macro-F1 (Ripe/Overripe), percentage points, candidate minus reference, with the fruit-cluster bootstrap 95% interval of the round scripts (2,000 resamples, seed 42). "
  "*registered* = v2.3.2 as shipped; *W0* and *W1* = same code, same platform, same run (knock CNNs on the GPU, see section 7). Decision = the registered decision rule of that round.\n")
rows = []
for r in PR.itertuples():
    rows.append({"round": r.round, "contrast": f"{r.contrast}: {r.candidate} − {r.reference}",
                 "registered": ci(r.d_f1_pp_registered, r.ci_lo_registered, r.ci_hi_registered), "W0": ci(r.d_f1_pp_W0, r.ci_lo_W0, r.ci_hi_W0), "W1": ci(r.d_f1_pp_W1, r.ci_lo_W1, r.ci_hi_W1),
                 "W1 − W0": f"{r.delta_W1_minus_W0_pp:+.2f}", "W0 − registered": f"{r.delta_W0_minus_registered_pp:+.2f}",
                 "Holm p (reg / W0 / W1)": f"{r.p_holm_registered:.3f} / {r.p_holm_W0:.3f} / {r.p_holm_W1:.3f}",
                 "decision (reg / W0 / W1)": " / ".join("beneficial" if x else "not beneficial" for x in [r.decision_registered, r.decision_W0, r.decision_W1])})
A(md(pd.DataFrame(rows))); A("")
A(f"- Registered decisions changed by the window (W1 versus W0): **{WR['registered_decisions_changed_W1_vs_W0']}**; W1 versus the registered results: **{WR['registered_decisions_changed_W1_vs_registered']}**. Every primary contrast stays \"not beneficial\".")
mv = PR[PR.delta_W1_minus_W0_pp.abs() >= 1]
A(f"- Primary contrasts that move by 1 pp or more between W0 and W1: {', '.join(f'{r.contrast} ({r.delta_W1_minus_W0_pp:+.2f} pp)' for r in mv.itertuples()) or 'none'}. "
  f"Largest move: {WR['max_abs_move_of_a_primary_contrast_W1_vs_W0_pp']:.2f} pp.")
A("- W0 reproduces the registered contrast exactly wherever no knock CNN was retrained (PC1, rounds 2, 3, 5, 6, 7: W0 − registered = 0.00). Where a knock CNN was retrained on the GPU "
  "(PA1, PA2 through M1; P1, P2 through K1 and K4) W0 differs from the registered CPU fit by more than W1 differs from W0 (columns *W0 − registered* and *W1 − W0*).")
x = PR[PR.contrast == "PA1"].iloc[0]
A(f"- PA1 under the GPU refit is more negative than registered and its interval excludes zero under both windows (W0 {ci(x.d_f1_pp_W0, x.ci_lo_W0, x.ci_hi_W0)}, W1 {ci(x.d_f1_pp_W1, x.ci_lo_W1, x.ci_hi_W1)}; "
  f"registered {ci(x.d_f1_pp_registered, x.ci_lo_registered, x.ci_hi_registered)}); the Holm-adjusted p stays above 0.05 and the direction is against anchored standardization, so the decision is unchanged.\n")
if os.path.exists(f"{D}/endpoint_prediction_changes.csv"):            # endpoint_prediction_changes.py (added after the platform restart)
    EC = rd("endpoint_prediction_changes.csv").fillna(""); ea = EC[EC.batch == "all"]
    A("Endpoint predictions that change between W1 and W0 (LOBO, the split of every primary contrast; `endpoint_prediction_changes.csv`, which also lists the sessions):\n")
    def _where(r):
        g = EC[(EC["round"] == r["round"]) & (EC.arm == r.arm) & (EC.batch != "all") & (EC.predictions_changed > 0)]
        return ", ".join(f"{b} {n}" for b, n in zip(g.batch, g.predictions_changed))
    A(md(pd.DataFrame(dict(round=ea["round"].values, arm=ea.arm.values, endpoint_sessions=ea.endpoint_sessions.values, changed=ea.predictions_changed.values,
                           by_batch=[_where(r) for _, r in ea.iterrows()], W0_correct_of_changed=ea.W0_correct_among_changed.values,
                           W1_correct_of_changed=ea.W1_correct_among_changed.values))))
    A("")
A("## 6. Wording conditions (rounds 4–7)\n")
A(md(WC)); A("")
A(f"Wording conditions changed by the window: {int(WC.changed_W1_vs_W0.sum())}; against the registered results: {int(WC.changed_W1_vs_registered.sum())}. The round-7 conditions are unchanged.\n")
_ninner = 0; _selsame = True
for _r in [2, 3]:
    _a, _b = (pd.read_csv(f"{D}/{w}/round{_r}/selection.csv") for w in ["W0", "W1"]); _selsame &= bool((_a.selected == _b.selected).all())
    _ninner += int((np.abs(_a.drop(columns=["held_out", "selected"]).values - _b.drop(columns=["held_out", "selected"]).values) > 1e-12).sum())
_s23 = SCO[SCO["round"].isin([2, 3]) & (SCO.batch != "all_268")]; _tot23 = len(_s23); _nsc23 = int((_s23.delta_W1_minus_W0_pp.abs() > 1e-9).sum())
P = SCO[(SCO.batch == "pooled") & (SCO.scope.fillna("").isin(["", "endpoint"]))].copy()
A("## 7. What moved, by round (pooled endpoint macro-F1 of every arm)\n")
g = P.assign(changed=P.delta_W1_minus_W0_pp.abs() > 1e-9, platform=P.delta_W0_minus_registered_pp.abs() > 1e-9).groupby("round").agg(
    arms=("arm", "size"), changed_W1_vs_W0=("changed", "sum"), max_abs_change_W1_vs_W0_pp=("delta_W1_minus_W0_pp", lambda v: v.abs().max()),
    differ_W0_vs_registered=("platform", "sum"), max_abs_W0_vs_registered_pp=("delta_W0_minus_registered_pp", lambda v: v.abs().max())).reset_index()
A(md(g)); A("")
ch = P[P.delta_W1_minus_W0_pp.abs() > 1e-9][["round", "arm", "value_registered", "value_W0", "value_W1", "delta_W1_minus_W0_pp", "delta_W0_minus_registered_pp"]].drop_duplicates(["arm", "value_W0", "value_W1"])
A("Arms whose pooled endpoint score changes between W0 and W1 (references that reappear in later rounds listed once):\n"); A(md(ch, "{:.3f}")); A("")
A("- Rounds 2 and 3: the AdaBN probabilities of the Overmature batch change (max |difference| "
  f"{PDF[(PDF.comparison == 'W1 vs W0') & PDF.source.str.startswith('round2 cnn_sessions') & PDF.arm.str.startswith('tri')].max_abs_diff.max():.3f}), "
  f"{_ninner} inner selection scores change, the selected candidates are the same ({_selsame}), and {_nsc23} of {_tot23} endpoint score rows of rounds 2–3 change.")
A("- All-session score rows (round-1 scopes `all_model_scored` and `all_capture_day_anchors`, round-2 `all_268`) are computed on the 255 sessions with a known status under W1, so they are not comparable row by row with W0.")
r6 = P[(P["round"] == 6) & (P.arm == "lobo:R6")].iloc[0]; r7 = P[(P["round"] == 7) & (P.arm == "lobo:R7")].iloc[0]
A(f"- Round 6: R6 {r6.value_W0:.4f} → {r6.value_W1:.4f} (the three logit shifts change because 13 intake sessions leave the Overmature mean; one Mature endpoint prediction changes). "
  f"Round 7: R7 {r7.value_W0:.4f} → {r7.value_W1:.4f} (no endpoint prediction of R7 changes); R7-ce changes by {P[(P['round'] == 7) & (P.arm == 'lobo:R7-ce')].delta_W1_minus_W0_pp.iloc[0]:+.2f} pp.")
b7 = BD[BD["round"] == 7]
A(f"- Batch decodability on intake units (`batch_decodability_by_window.csv`): round-5 embeddings change by at most {BD[BD['round'] == 5].delta_W1_minus_W0.abs().max():.3f} in balanced accuracy; "
  f"the F3 blocks stay perfectly decodable before centring ({b7[b7.step == 'before'].balanced_accuracy_batch_W1.iloc[0]:.3f}) and at {b7[b7.step == 'after'].balanced_accuracy_batch_W1.iloc[0]:.3f} after centring "
  f"(W0 {b7[b7.step == 'after'].balanced_accuracy_batch_W0.iloc[0]:.3f}).")
A("- Full tables: `scores_by_window.csv` (every score row), `probability_diff_by_arm.csv`, and the complete round outputs in `W0/` and `W1/`.\n")
A("## 8. Platforms and controls\n")
vs = open(f"{D}/host_fits/W1/logs/versions.txt").read().strip().split("\n")
A(f"- **Knock-CNN refits** (round-1 M1: 3 LOBO + 5 primary-partition fits; round-4 K1–K6: 18 LOBO + 30 primary-partition fits; per window): GPU host, {vs[1]}; {vs[0]}; `CNN_DEVICE=cuda`, deterministic cuDNN, TF32 off, one fit at a time. "
  "The registered fits were CPU fits on the Mac (torch 2.14.1).")
A("- **Re-application of shipped networks** (round-1 M3/M4/M5/M6, round-2 AdaBN, M1 anchor sensitivity) and the **embedding probes** (round-5 `fit` and `diagnose`, round-6 `fit6`, round-7 `fit7`): same host, CPU only, 4 threads, the frozen round-5 embeddings in `~/durian_r5/emb`.")
A("- **Classical models and all scoring**: Mac, conda env `durian` (scikit-learn 1.9.1, pandas 3.1.0), `OMP_NUM_THREADS=4`, via `run_window.sh`.")
v = J("verify_sound_inputs.json")
A(f"- **Inputs of the knock CNN on the host verified before any fit** (`controls/verify_sound_inputs.json`): knock table byte-identical to the package; recording labels, exclusion list and folds equal to the package; "
  f"the shipped networks re-applied to the host's log-mel array reproduce the shipped knock probabilities (max |difference| {v['reapply_max']:.1e} over 11 networks).")
A("- **The switches leave the registered analysis unchanged**: W0 with the shipped CNN/probe inputs, run through the patched scripts, reproduces all 57 shipped tables of rounds 1–7 and the 7 audit JSON files exactly "
  "(`controls/W0_shipped_inputs_compare.log`, max |difference| 0). On the host CPU the original and the patched `cnn_common.py` and `paired_cnn.py` give bit-identical knock probabilities in the default environment "
  "(`controls/default_path_cpu_check.json`).")
if os.path.exists(f"{C}/gpu_determinism_check.json"):
    g = J("gpu_determinism_check.json"); _k = [k for k in g if k != "description"]
    A(f"- **GPU determinism**: the same fit run twice on the host with `CNN_DEVICE=cuda` ({', '.join(_k)}) is bit-identical "
      f"({all(g[k]['bit_identical'] for k in _k)}; `controls/gpu_determinism_check.json`).")
if os.path.exists(f"{C}/run_all_ANCHOR_stage_patched_scripts.log"):
    _l = open(f"{C}/run_all_ANCHOR_stage_patched_scripts.log").read() + open(f"{C}/run_all_ANCHOR_stage_tail.log").read()
    _ok = sum(1 for s in _l.splitlines() if s.startswith("ok "))
    A(f"- **Shipped `run_all.sh` ANCHOR block with the patched scripts** (default window): v21, round2–round7, S24–S29 and the protocol tables regenerated and compared with the shipped files, "
      f"{_ok} tables reported identical (`controls/run_all_ANCHOR_stage_patched_scripts.log`, `controls/run_all_ANCHOR_stage_tail.log`; the block was run on its own, with the outputs of stages 1–4 copied from `results/`, see DEVIATIONS.md).")
pw = PDF[PDF.comparison == "W0 vs registered"]
cpu = pw[pw.source.isin(["round1 lobo_cnn_sessions", "round2 cnn_sessions (AdaBN)"]) & ~pw.arm.isin(["sound_cnn|M1"])].max_abs_diff.max()
emb = pw[pw.source.isin(["round5 probes", "round6 probes with intake rows", "round7 RtA scores and thresholds"])].max_abs_diff.max()
cl = pw[pw.source.str.contains("classical|baselines|within_batch")].max_abs_diff.max()
A(f"- **W0 against the registered results, by platform** (`probability_diff_by_arm.csv`): classical models on the Mac max |difference| {cl:.1e}; embedding probes on the host {emb:.1e}; "
  f"re-applied shipped networks on the host CPU {cpu:.1e}; retrained knock CNNs (GPU versus registered CPU) up to {pw[pw.source.str.contains('knock CNN')].max_abs_diff.max():.2f} in knock probability, "
  "i.e. a different fit (section 5, column *W0 − registered*).")
if os.path.exists(f"{C}/clean_rerun_host_compare.csv"):
    cr = pd.read_csv(f"{C}/clean_rerun_host_compare.csv")
    A(f"- **Clean rerun.** Host: all fits of both windows were rerun with the final code into an empty directory; {len(cr)} output files compared with the first run: "
      f"{', '.join(f'{v} {k}' for k, v in cr.status.value_counts().items())} (`controls/clean_rerun_host_compare.csv`). "
      "Mac: `run_anchor_window.sh` regenerated every table of this directory from the host fits into an empty directory; all identical (`controls/clean_rerun_mac_compare.log`).")
A("")
if os.path.exists(f"{D}/seed_control_summary.csv"):
    SU = rd("seed_control_summary.csv"); nc = J("round4_norm_constants.json")
    A("## 9. Exploratory addition (not in the plan): seed replicates of the retrained knock CNNs\n")
    A("The round-4 networks change under W1 only through their two input normalization constants: "
      + "; ".join(f"{k.split('|')[1]}: mean {nc['W0|' + k.split('|')[1]]['mel_mean']:.5f} → {nc[k]['mel_mean']:.5f}, SD {nc['W0|' + k.split('|')[1]]['mel_std']:.5f} → {nc[k]['mel_std']:.5f}" for k in nc if k.startswith("W1"))
      + ". To see how such a refit compares with ordinary refit variability, M1, K1 and K4 (LOBO) were refitted with seeds 43–46 under both windows (seed 42 = main run); pooled endpoint macro-F1 and the three contrasts, in pp "
        "(`seed_control.csv`, `seed_control_summary.csv`; point estimates only, no interval):\n")
    A(md(SU[["quantity", "n_seeds", "W0_seed42", "W0_mean", "W0_sd", "W0_min", "W0_max", "W1_seed42", "W1_mean", "W1_sd", "W1_min", "W1_max", "W1_minus_W0_seed42", "W1_minus_W0_mean", "W1_minus_W0_sd", "W1_minus_W0_min", "W1_minus_W0_max"]], "{:.1f}")); A("")
    s = SU.set_index("quantity")
    sh = [abs(nc[k]["mel_mean"] - nc["W0|" + k.split("|")[1]]["mel_mean"]) / nc["W0|" + k.split("|")[1]]["mel_std"] for k in nc if k.startswith("W1")]
    A(f"Size of that input change: the mean moves by {min(sh):.4f} to {max(sh):.4f} training SD (0 where the Overmature batch is held out). "
      "Scope of this control: 5 seeds (42-46) x 2 windows x 3 arms x 3 LOBO fits; seeds 43-46 are 72 extra fits. Every seed is reported; none was selected or dropped. "
      "It was added after the W0/W1 tables had been seen, so it is exploratory and does not replace the planned seed-42 comparison to which the wording rule is applied.\n")
    A("Read literally: across five seeds the between-seed SD under W0 is "
      + ", ".join(f"{q} {s.loc[q, 'W0_sd']:.1f} pp" for q in ["PA1", "P1", "P2"])
      + "; the mean W1 − W0 difference over the same seeds is "
      + ", ".join(f"{q} {s.loc[q, 'W1_minus_W0_mean']:+.1f} pp (range {s.loc[q, 'W1_minus_W0_min']:+.1f} to {s.loc[q, 'W1_minus_W0_max']:+.1f})" for q in ["PA1", "P1", "P2"])
      + ".\n")
    A(f"- The seed-42 moves between windows (PA1 {s.loc['PA1', 'W1_minus_W0_seed42']:+.1f}, P1 {s.loc['P1', 'W1_minus_W0_seed42']:+.1f}, P2 {s.loc['P2', 'W1_minus_W0_seed42']:+.1f} pp) are smaller than, or of the order of, "
      "the between-seed SD of the same contrast under one window. For these three contrasts the 1 pp threshold of the wording rule is below the refit noise.")
    A(f"- PA1: the seed-42 move and the five-seed mean move have opposite signs ({s.loc['PA1', 'W1_minus_W0_seed42']:+.1f} versus {s.loc['PA1', 'W1_minus_W0_mean']:+.1f} pp, SD of the paired difference {s.loc['PA1', 'W1_minus_W0_sd']:.1f} pp, n = 5). "
      "No direction of the window effect on PA1 is claimed.")
    for _c in ["PA1", "P1"]:                              # the sentence below is only written if it is true
        _reg = PR[PR.contrast == _c].d_f1_pp_registered.iloc[0]; assert s.loc[_c, "W0_min"] <= _reg <= s.loc[_c, "W0_max"], (_c, _reg)
    A(f"- The registered CPU values of PA1 and P1 lie inside the five-seed GPU range under W0 (PA1 {s.loc['PA1', 'W0_min']:+.1f} to {s.loc['PA1', 'W0_max']:+.1f}, P1 {s.loc['P1', 'W0_min']:+.1f} to {s.loc['P1', 'W0_max']:+.1f} pp), "
      "so the W0 - registered gaps of section 5 are consistent with one seed's draw rather than with a platform offset; five seeds cannot exclude an offset.\n")
_same = PR[PR.delta_W1_minus_W0_pp.abs() < 1e-9]; assert sorted(_same["round"].unique()) == [2, 3, 5, 7] and set(PR[PR["round"].isin([2, 3, 5, 7])].contrast) == set(_same.contrast), _same
assert bool(EP.identical_session_set_W0_W1.all()) and CD[CD.window.isin(["W0", "W1"])].groupby("population").macro_f1_RO.nunique().eq(1).all() and int(WC.changed_W1_vs_W0.sum()) == 0
A("## 10. Wording rule (plan RA1), applied literally\n")
A(f"> {WR['rule']}\n")
A(f"- Registered decisions changed: {WR['registered_decisions_changed_W1_vs_W0']}.")
A(f"- Largest move of a primary contrast: {WR['max_abs_move_of_a_primary_contrast_W1_vs_W0_pp']:.2f} pp; contrasts moving by 1 pp or more: "
  + ", ".join(f"{m['contrast']} (round {m['round']}; registered {m['d_f1_pp_registered']:+.1f}, W0 {m['d_f1_pp_W0']:+.1f}, W1 {m['d_f1_pp_W1']:+.1f} pp)" for m in WR["primary_contrasts_moving_1pp_or_more"]) + ".")
A(f"- **Outcome: \"unchanged\" may {'be' if WR['unchanged_may_be_written'] else 'NOT be'} written.** "
  + ("" if WR["unchanged_may_be_written"] else "The second condition fails. The W1 figures are to be given in the main text beside the registered ones and the changed items named: "
     + ", ".join(m["contrast"] for m in WR["primary_contrasts_moving_1pp_or_more"]) + ". What can be written: no registered decision and no wording condition changes; anchor counts 162 → 149 (Overmature 49 → 36), "
       "13 sessions isolated as uncertain; the endpoint populations (106 and 104 sessions) and CDR-RO are identical; the primary contrasts of rounds 2, 3, 5 and 7 are identical and that of round 6 moves by "
       f"{PR[PR.contrast == 'R6'].delta_W1_minus_W0_pp.iloc[0]:+.2f} pp.") + "\n")
A("## 11. Limitations\n")
A("- The date conflict is isolated, not resolved: whether the 13 fruits were captured on the harvest day with a wrong logged date, or before a later logged harvest, cannot be told from the deposit. W1 treats them as unusable for anchoring and for endpoint scoring; their Unripe label is kept and they stay in three-class training sets.")
A("- W0 and W1 were compared on the same platform, but for the knock CNNs that platform (GPU) is not the registered one (CPU). The registered and W0 values of PA1, PA2, P1 and P2 differ by a refit, "
  "and that difference is larger than the window effect; a knock-CNN contrast on about 105 endpoint sessions is not stable to refitting at the 1 pp level the wording rule uses.")
A("- A retrained network responds to any perturbation of its inputs; for round 4 the only input change under W1 is in the two normalization constants (section 9 gives its size). Whether the W1 − W0 differences of K1–K6 reflect that change or refit sensitivity "
  "cannot be separated at seed 42 alone; the seed replicates (section 9) are exploratory and small (five seeds, LOBO fits of three arms, no interval).")
A("- Under W1 the Overmature batch has 36 instead of 49 anchor fruits; anchor statistics of that batch are estimated from fewer captures. The anchor-sensitivity draws (10/20/40 %) are drawn among the remaining anchor fruits and are not comparable draw by draw with W0.")
A("- A1ft was not refitted (identical index sets); M0, M2 and the round-2 networks were not refitted (no anchor input); their registered CPU fits are used under both windows.")
A("- Intervals are the fruit-cluster bootstrap intervals of the round scripts (2,000 resamples, seed 42); no new multiplicity adjustment was made for the sensitivity analysis.")
open(f"{D}/RESULTS_SUMMARY.md", "w").write("\n".join(L) + "\n"); print("written", f"{D}/RESULTS_SUMMARY.md", len(L), "lines")
