"""Revision 1b, B6(a) summary: thermal procedure on ambient-subtracted vs original features (ten partitions), the ambient-proxy-only
reference, and the session ambient proxy by label and harvest batch (descriptive).
usage (repo root): python src/revision1b/b6_thermal/summarize_b6a.py DIR   (DIR = results/revision1b/b6_thermal)
writes DIR/thermal_ambient_summary.csv, DIR/thermal_ambient_contrasts.csv, DIR/ambient_proxy_by_label.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common_b57 as common  # noqa: E402

D = sys.argv[1]; E = common.sessions(); y = E.y.values; fr = E.fruit_id.values
S = pd.read_parquet(f"{D}/ambient/session_oof.parquet").sort_values(["partition", "estimate", "session_id"]).reset_index(drop=True)
v17 = pd.read_parquet(os.path.join(common.ROOT, "results", "v17", "matched_space_session_oof.parquet"))
for P in common.PARTS:   # the 'original' arms equal the shipped thermal estimates (partition-0 thermal does not involve the knock CNN)
    for e, ref in [("thermal_nestedfam_original", "nestedfam_thermal"), ("thermal_fixed_svm_rbf_original", "fixed_thermal")]:
        a = S[(S.partition == P) & (S.estimate == e)][common.CL].values
        b = v17[(v17.partition == P) & (v17.estimate == ref)].sort_values("session_id")[common.CL].values; assert np.abs(a - b).max() < 1e-12, (P, e)
B, SUM, folds = common.summarize(S, y)
SUM.to_csv(f"{D}/thermal_ambient_summary.csv", index=False)
rows = []
for c, r in [("thermal_nestedfam_ambient_sub", "thermal_nestedfam_original"), ("thermal_fixed_svm_rbf_ambient_sub", "thermal_fixed_svm_rbf_original"),
             ("thermal_ambient_proxy_only", "thermal_nestedfam_original")]:
    x = common.contrast(folds, c, r, common.PARTS, S, y, fr); x["rule"] = common.interval_rule(x["d_f1_ci_lo_pp"], x["d_f1_ci_hi_pp"]); rows.append(x)
pd.DataFrame(rows).to_csv(f"{D}/thermal_ambient_contrasts.csv", index=False)
f = pd.read_parquet(f"{os.environ['DURIAN_INTERMEDIATE']}/features/features_thermal.parquet")
s = f.groupby("session_id").agg(ambient_proxy_c=("ambient_c", "mean"), batch=("Maturity_Stage", "first")).reindex(E.session_id)
s["label"] = E.label_common.values
A = s.groupby(["batch", "label"]).ambient_proxy_c.agg(["count", "mean", "std", "min", "max"]).reset_index()
A = pd.concat([A, s.groupby("label").ambient_proxy_c.agg(["count", "mean", "std", "min", "max"]).reset_index().assign(batch="all")], ignore_index=True)
A.to_csv(f"{D}/ambient_proxy_by_label.csv", index=False)
print(SUM[["estimate", "ten_foldmean_f1_mean", "f1_ci_lo", "f1_ci_hi", "primary_foldmean_f1"]].round(3).to_string(index=False))
print(pd.DataFrame(rows)[["candidate", "reference", "d_f1_pp", "d_f1_ci_lo_pp", "d_f1_ci_hi_pp", "primary_pooled_d_f1_pp", "boot_d_f1_lo_pp", "boot_d_f1_hi_pp", "rule"]].round(2).to_string(index=False))
print(A.round(2).to_string(index=False))
