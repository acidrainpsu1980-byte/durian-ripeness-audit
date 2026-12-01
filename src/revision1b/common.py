"""Revision 1b (docs/ANALYSIS_PLAN_revision1b.md, tag prereg-revision1b): shared data and statistics helpers.

Sessions: the 268 evaluation sessions of audit/sessions.csv (in_evaluation_268), reconstructed (common) label
(Unripe 0, Ripe 1, Overripe 2), ten fruit partitions fold_p0..fold_p9 (identical to src/nested_selection/partitions.csv).
Metadata features (no sensor):
  date    capture date, one-hot over the dates of the training data (an unseen date is all zeros)
  days    days_from_recorded_harvest
  order   intake (first session of the fruit among all 315 sessions of audit/sessions.csv) and the session's rank
          among the fruit's sessions (1 = first)
Intervals: corrected resampled t interval (Nadeau-Bengio, src/nested_selection/stats4.py) over 10 partitions x 5 folds with
n_test/n_train = 0.25, as for H1-H3; fruit-cluster bootstrap (2000 resamples, seed 42) on the primary partition.
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "nested_selection"))
import stats4  # noqa: E402

SEED = 42
PARTS = [f"p{i}" for i in range(10)]
CLS = ["Unripe", "Ripe", "Overripe"]
BATCHES = ["Immature", "Mature", "Overmature"]
TEST_FRAC = 0.25
OUT_ROOT = os.environ.get("REV1B_OUT", os.path.join(ROOT, "results", "revision1b"))


def out_dir(name):
    d = os.path.join(OUT_ROOT, name); os.makedirs(d, exist_ok=True); return d


def sessions(all_sessions=False):
    """Session table with metadata features; the 268 evaluation sessions unless all_sessions."""
    S = pd.read_csv(os.path.join(ROOT, "audit", "sessions.csv"))
    F = pd.read_csv(os.path.join(ROOT, "audit", "fruits.csv"))[["fruit_id", "Maturity_Stage"]]
    S["date_dt"] = pd.to_datetime(S.date)
    S = S.sort_values(["fruit_id", "date_dt", "session_id"], kind="mergesort")
    S["rank"] = S.groupby("fruit_id").cumcount() + 1
    S["intake"] = (S["rank"] == 1).astype(int)
    S = S.merge(F, on="fruit_id", how="left").rename(columns={"Maturity_Stage": "batch"})
    A = pd.read_csv(os.path.join(ROOT, "results", "v21", "anchor_sessions.csv")).set_index("session_id")
    S["anchor"] = S.session_id.map(A.anchor).astype(bool)
    S["endpoint"] = ~S.anchor            # anchor_window.read: endpoint = neither anchor nor uncertain (W0: none uncertain)
    S["days"] = S.days_from_recorded_harvest.astype(float)
    if not all_sessions:
        S = S[S.in_evaluation_268.astype(str) == "True"].copy()
    S["y"] = S.label_common.map({c: i for i, c in enumerate(CLS)})
    for c in ["session_id", "date", "label_common", "batch"]:
        S[c] = np.asarray(S[c].astype(str), dtype=object)     # numpy object arrays (pandas >= 3 defaults to Arrow strings)
    S = S.sort_values("session_id").reset_index(drop=True)
    return S


def fold(S, p):
    return S[f"fold_{p}"].values.astype(int)


def mf1(y, p, labels=None):
    return f1_score(y, p, average="macro", labels=labels, zero_division=0)


def fold_scores(y, pred, fo, labels=None):
    """fold-level macro-F1 and accuracy (lists over folds 0..4)"""
    f = [mf1(y[fo == k], pred[fo == k], labels) for k in range(5)]
    a = [accuracy_score(y[fo == k], pred[fo == k]) for k in range(5)]
    return f, a


def nb(d50):
    r = stats4.nb_corrected_t(np.asarray(d50, float), TEST_FRAC)
    return r["mean"], r["ci"][0], r["ci"][1], r["p"]


def summarize(preds, y, folds, labels=None, primary="p0"):
    """preds: {partition: predicted labels}; folds: {partition: fold array}. Ten-partition fold-mean summary with
    the corrected resampled interval of the mean (50 fold values), pooled values, and the primary-partition values."""
    F50, A50, pf, pa, pp = [], [], [], [], []
    for p in PARTS:
        f, a = fold_scores(y, preds[p], folds[p], labels); F50 += f; A50 += a
        pf.append(np.mean(f)); pa.append(np.mean(a)); pp.append(mf1(y, preds[p], labels))
    mf, lf, hf, _ = nb(F50); ma, la, ha, _ = nb(A50)
    f0, a0 = fold_scores(y, preds[primary], folds[primary], labels)
    return dict(ten_foldmean_f1=mf, ten_f1_ci_lo=lf, ten_f1_ci_hi=hf, ten_f1_min=min(pf), ten_f1_max=max(pf),
                ten_foldmean_acc=ma, ten_acc_ci_lo=la, ten_acc_ci_hi=ha, ten_pooled_f1=float(np.mean(pp)),
                primary_foldmean_f1=float(np.mean(f0)), primary_foldmean_acc=float(np.mean(a0)),
                primary_pooled_f1=mf1(y, preds[primary], labels), primary_pooled_acc=accuracy_score(y, preds[primary]))


def contrast(pc, pr, y, folds, fruit, labels=None, primary="p0", n_boot=2000):
    """pc, pr: {partition: predictions} of candidate and reference. D = candidate - reference (macro-F1 and accuracy)."""
    dF, dA = [], []
    for p in PARTS:
        fc, ac = fold_scores(y, pc[p], folds[p], labels); fr, ar = fold_scores(y, pr[p], folds[p], labels)
        dF += list(np.subtract(fc, fr)); dA += list(np.subtract(ac, ar))
    mf, lf, hf, pf_ = nb(dF); ma, la, ha, pa_ = nb(dA)
    bs = boot(y, pr[primary], pc[primary], fruit, labels, n_boot)
    dpart = np.array(dF).reshape(10, 5).mean(1)
    return dict(d_f1_pp=100 * mf, d_f1_ci_lo_pp=100 * lf, d_f1_ci_hi_pp=100 * hf, p_nb_f1=pf_,
                d_acc_pp=100 * ma, d_acc_ci_lo_pp=100 * la, d_acc_ci_hi_pp=100 * ha, p_nb_acc=pa_,
                partitions_favouring_candidate=int((dpart > 0).sum()),
                primary_pooled_d_f1_pp=100 * (mf1(y, pc[primary], labels) - mf1(y, pr[primary], labels)),
                primary_boot_d_f1_lo_pp=100 * bs[0], primary_boot_d_f1_hi_pp=100 * bs[1])


def boot(y, p_ref, p_cand, fruit, labels=None, n_boot=2000, seed=SEED):
    """fruit-cluster bootstrap 95% interval of the pooled macro-F1 difference (candidate - reference)"""
    rng = np.random.default_rng(seed); cl = np.unique(fruit); idx = {c: np.flatnonzero(fruit == c) for c in cl}
    d = []
    for _ in range(n_boot):
        s = np.concatenate([idx[c] for c in rng.choice(cl, len(cl), replace=True)])
        d.append(mf1(y[s], p_cand[s], labels) - mf1(y[s], p_ref[s], labels))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def wording(lo):
    """plan wording rule for an interval lower bound of D (any scale)"""
    return "adds information beyond acquisition timing" if lo > 0 else "not shown to add information beyond acquisition timing"
