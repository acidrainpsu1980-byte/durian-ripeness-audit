"""Revision 1b, B6(b) summary: session macro-F1 with k = 1, 2 captures per session vs all captures, and the fusion-minus-sound
contrasts at each k. For each draw the ten-partition mean of fold-mean macro-F1 is computed; reported: mean over the 20 draws, SD and
2.5-97.5% range over draws; the differences (k minus all; fusion or sensor minus sound at the same k) as draw-averaged fold
differences with the corrected resampled 95% interval over the 10 x 5 folds.
usage: python src/revision1b/b6_captures/summarize_b6b.py DIR   -> DIR/capture_count_summary.csv, DIR/capture_count_contrasts.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common_b57 as common  # noqa: E402

D = sys.argv[1]; F = pd.read_parquet(f"{D}/fold_scores.parquet")
PM = F.groupby(["k", "draw", "estimate", "partition"])[["macro_f1", "accuracy"]].mean().reset_index()
TM = PM.groupby(["k", "draw", "estimate"])[["macro_f1", "accuracy"]].mean().reset_index()
rows = []
for (k, e), g in TM.groupby(["k", "estimate"]):
    rows.append(dict(k=k, estimate=e, draws=len(g), ten_f1_mean_over_draws=g.macro_f1.mean(),
                     ten_f1_sd_over_draws=g.macro_f1.std(ddof=1) if len(g) > 1 else 0.0,
                     ten_f1_draw_p2_5=np.percentile(g.macro_f1, 2.5), ten_f1_draw_p97_5=np.percentile(g.macro_f1, 97.5),
                     ten_acc_mean_over_draws=g.accuracy.mean()))
SUM = pd.DataFrame(rows); SUM.to_csv(f"{D}/capture_count_summary.csv", index=False)
FA = F.groupby(["k", "estimate", "partition", "fold"])[["macro_f1", "accuracy"]].mean()   # draw-averaged fold values


def fv(k, e, m="macro_f1"):
    return FA.loc[(k, e)].sort_index()[m].values


crow = []
ests = sorted(F.estimate.unique()); SND = "fixed_sound"
for k in ["1", "2"]:
    for e in ests:
        for m in ["macro_f1", "accuracy"]:
            nb = common.stats4.nb_corrected_t(fv(k, e, m) - fv("all", e, m), common.TEST_FRAC)
            crow.append(dict(contrast=f"{e}: k={k} minus all", metric=m, k=k, d_pp=100 * nb["mean"], ci_lo_pp=100 * nb["ci"][0], ci_hi_pp=100 * nb["ci"][1]))
for k in ["all", "1", "2"]:
    for e in [x for x in ests if x != SND]:
        nb = common.stats4.nb_corrected_t(fv(k, e) - fv(k, SND), common.TEST_FRAC)
        crow.append(dict(contrast=f"{e} minus {SND} (k={k})", metric="macro_f1", k=k, d_pp=100 * nb["mean"], ci_lo_pp=100 * nb["ci"][0], ci_hi_pp=100 * nb["ci"][1]))
C = pd.DataFrame(crow); C["rule"] = [common.interval_rule(a, b) for a, b in zip(C.ci_lo_pp, C.ci_hi_pp)]
C.to_csv(f"{D}/capture_count_contrasts.csv", index=False)
print(SUM.round(3).to_string(index=False)); print(C[C.metric == "macro_f1"].round(2).to_string(index=False))
