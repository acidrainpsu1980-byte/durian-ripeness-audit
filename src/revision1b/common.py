"""Revision 1b (docs/ANALYSIS_PLAN_revision1b.md), shared helpers for B5-B7.

Evaluation set: the 268 sessions of audit/sessions.csv (in_evaluation_268) with the reconstructed (common) label; ten fruit
partitions fold_p0..fold_p9 (identical to src/nested_selection/partitions.csv, asserted). Summaries follow
src/nested_selection/primary_metric.py: fold-mean (mean over one partition's five outer folds), pooled (all 268 out-of-fold
predictions of a partition), ten-partition mean; intervals = corrected resampled t interval (Nadeau-Bengio, stats4.nb_corrected_t,
n_test/n_train = 0.25) over the 10 x 5 fold values, and for the primary partition the fruit-cluster bootstrap (2000 resamples, seed 42).
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, accuracy_score, recall_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "nested_selection"))
os.environ.setdefault("DURIAN_INTERMEDIATE", os.path.join(ROOT, "intermediate_common"))
os.environ.setdefault("EMB_MOBILENET", os.path.join(ROOT, "intermediate_common", "rgb", "emb_mobilenetv2.npy"))
import stats4  # noqa: E402

CL = ["p_Unripe", "p_Ripe", "p_Overripe"]
LAB = {"Unripe": 0, "Ripe": 1, "Overripe": 2}
PARTS = [f"p{i}" for i in range(10)]
TEST_FRAC = 0.25
SEED = 42


def sessions():
    """268 evaluation sessions: session_id, fruit_id, y, fold_p0..fold_p9 (+ date, days_from_recorded_harvest)."""
    a = pd.read_csv(os.path.join(ROOT, "audit", "sessions.csv"))
    e = a[a.in_evaluation_268.astype(str) == "True"].copy()
    e["y"] = e.label_common.map(LAB).astype(int); e["fruit_id"] = e.fruit_id.astype(int)
    e = e.sort_values("session_id").reset_index(drop=True); assert len(e) == 268
    st = pd.read_csv(os.path.join(ROOT, "results", "session_table.csv"))
    st = st[st.in_main_analysis.astype(str) == "True"].set_index("session_id")
    assert (st.loc[e.session_id, "y"].values.astype(int) == e.y.values).all()
    pp = pd.read_csv(os.path.join(ROOT, "src", "nested_selection", "partitions.csv")).set_index("fruit_id")
    for p in PARTS: assert (pp.loc[e.fruit_id, p].values == e[f"fold_{p}"].values).all(), p
    return e


def fruit_fold(P):
    """fruit_id -> outer fold of partition P (src/nested_selection/partitions.csv)."""
    return pd.read_csv(os.path.join(ROOT, "src", "nested_selection", "partitions.csv")).set_index("fruit_id")[P]


def to_session(prob, session_id, sid):
    """capture-level probabilities (n x 3, NaN = not predicted) -> session means for sessions sid (NaN where absent)."""
    t = pd.DataFrame(prob, columns=CL); t["session_id"] = np.asarray(session_id).astype(str)
    return t.dropna().groupby("session_id")[CL].mean().reindex(sid).values


def scores(y, pred, fold):
    fa = [accuracy_score(y[fold == k], pred[fold == k]) for k in range(5)]
    ff = [f1_score(y[fold == k], pred[fold == k], average="macro") for k in range(5)]
    rc = recall_score(y, pred, average=None, labels=[0, 1, 2])
    return dict(foldmean_f1=np.mean(ff), foldmean_acc=np.mean(fa), foldsd_f1=np.std(ff, ddof=1), pooled_f1=f1_score(y, pred, average="macro"),
                pooled_acc=accuracy_score(y, pred), recall_U=rc[0], recall_R=rc[1], recall_O=rc[2], fold_f1=ff, fold_acc=fa)


def summarize(S, y, primary="p0"):
    """S: long DataFrame partition, estimate, session_id, outer_fold, p_* (268 rows per partition x estimate, session order = y order).
    Returns (by_partition, summary) with ten-partition mean and corrected resampled 95% interval of the mean (macro-F1, accuracy)."""
    rows, folds = [], {}
    for (p, e), g in S.groupby(["partition", "estimate"], sort=False):
        pr = g[CL].values.argmax(1); r = scores(y, pr, g.outer_fold.values)
        folds[(p, e)] = (np.array(r.pop("fold_f1")), np.array(r.pop("fold_acc")))
        rows.append(dict(partition=p, estimate=e, **r))
    B = pd.DataFrame(rows); out = []
    for e, g in B.groupby("estimate", sort=False):
        parts = list(g.partition)
        f50 = np.concatenate([folds[(p, e)][0] for p in parts]); a50 = np.concatenate([folds[(p, e)][1] for p in parts])
        nf, na = stats4.nb_corrected_t(f50, TEST_FRAC), stats4.nb_corrected_t(a50, TEST_FRAC)
        r = dict(estimate=e, n_partitions=len(parts), ten_foldmean_f1_mean=g.foldmean_f1.mean(), f1_ci_lo=nf["ci"][0], f1_ci_hi=nf["ci"][1],
                 ten_foldmean_f1_min=g.foldmean_f1.min(), ten_foldmean_f1_max=g.foldmean_f1.max(), ten_pooled_f1_mean=g.pooled_f1.mean(),
                 ten_foldmean_acc_mean=g.foldmean_acc.mean(), acc_ci_lo=na["ci"][0], acc_ci_hi=na["ci"][1])
        if primary in parts:
            q = g[g.partition == primary].iloc[0]; r.update(primary_foldmean_f1=q.foldmean_f1, primary_pooled_f1=q.pooled_f1, primary_pooled_acc=q.pooled_acc)
        out.append(r)
    return B, pd.DataFrame(out), folds


def contrast(folds, cand, ref, parts, S=None, y=None, fruit=None, primary="p0"):
    """cand - ref: ten-partition mean of fold differences with the corrected resampled 95% interval (macro-F1 and accuracy, pp);
    primary-partition pooled difference with the fruit-cluster bootstrap interval when S is given."""
    df = np.concatenate([folds[(p, cand)][0] - folds[(p, ref)][0] for p in parts])
    da = np.concatenate([folds[(p, cand)][1] - folds[(p, ref)][1] for p in parts])
    nf, na = stats4.nb_corrected_t(df, TEST_FRAC), stats4.nb_corrected_t(da, TEST_FRAC)
    dp = np.array([np.mean(folds[(p, cand)][0] - folds[(p, ref)][0]) for p in parts])
    r = dict(candidate=cand, reference=ref, d_f1_pp=100 * nf["mean"], d_f1_ci_lo_pp=100 * nf["ci"][0], d_f1_ci_hi_pp=100 * nf["ci"][1], p_f1=nf["p"],
             d_acc_pp=100 * na["mean"], d_acc_ci_lo_pp=100 * na["ci"][0], d_acc_ci_hi_pp=100 * na["ci"][1],
             partitions_favouring_cand=int((dp > 0).sum()), partitions_tied=int((dp == 0).sum()))
    if S is not None:
        g = {e: S[(S.partition == primary) & (S.estimate == e)] for e in (cand, ref)}
        pc, pr_ = g[cand][CL].values.argmax(1), g[ref][CL].values.argmax(1)
        bt = stats4.fruit_bootstrap(y, pr_, pc, fruit, n_boot=2000, seed=SEED)
        r.update(primary_pooled_d_f1_pp=100 * (f1_score(y, pc, average="macro") - f1_score(y, pr_, average="macro")),
                 boot_d_f1_lo_pp=100 * bt["f1_ci"][0], boot_d_f1_hi_pp=100 * bt["f1_ci"][1])
    return r


def interval_rule(lo, hi):
    """wording of the plan: entirely above 0 / entirely below 0 / includes 0"""
    return "above_0" if lo > 0 else ("below_0" if hi < 0 else "includes_0")
