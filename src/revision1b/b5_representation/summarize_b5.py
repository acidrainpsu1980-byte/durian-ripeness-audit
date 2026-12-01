"""Revision 1b, B5 summary: rankings of the four sensors under (a) the same learner on hand-crafted features (L2 logistic
regression; LightGBM), (b) frozen embeddings + the same linear probe, beside the pipeline ranking (registered development
pipelines 'fixed_<sensor>' and nested-selected procedures 'nestedfam_<sensor>' of results/v17, registered ten-partition manifest:
partition 0 with the CPU knock CNN). Ten-partition mean of fold-mean session macro-F1 with the corrected resampled 95% interval;
pairwise sensor contrasts within each representation (corrected resampled interval; primary-partition fruit-cluster bootstrap).
usage (repo root): python src/revision1b/b5_representation/summarize_b5.py DIR   (DIR holds session_oof.parquet, probe_session_oof.parquet)
writes DIR/b5_summary.csv, DIR/b5_ranking.csv, DIR/b5_contrasts.csv
"""
import os, sys, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common_b57 as common  # noqa: E402

D = sys.argv[1]; SENS = ["thermal", "multispectral", "sound", "rgb"]
E = common.sessions(); y = E.y.values; fr = E.fruit_id.values
v17 = pd.read_parquet(os.path.join(common.ROOT, "results", "v17", "matched_space_session_oof.parquet"))
v17 = v17[v17.partition.isin(["p0cpu"] + [f"p{i}" for i in range(1, 10)])].replace({"partition": {"p0cpu": "p0"}})
FAM = {"pipeline_fixed": {s: f"fixed_{s}" for s in SENS}, "pipeline_nested": {s: f"nestedfam_{s}" for s in SENS},
       "hc_lr": {s: f"hc_lr_{s}" for s in SENS}, "hc_lgbm": {s: f"hc_lgbm_{s}" for s in SENS},
       "probe_r5": {"thermal": "probe_thermal_dinov2", "multispectral": "probe_multispectral_dinov2", "sound": "probe_sound_beats", "rgb": "probe_rgb_dinov2"},
       "probe_imagenet_rgb": {"rgb_efficientnetb0": "probe_rgb_efficientnetb0", "rgb_mobilenetv2": "probe_rgb_mobilenetv2"}}
S = pd.concat([v17[v17.estimate.isin(list(FAM["pipeline_fixed"].values()) + list(FAM["pipeline_nested"].values()))],
               pd.read_parquet(f"{D}/session_oof.parquet"), pd.read_parquet(f"{D}/probe_session_oof.parquet")], ignore_index=True)
S = S.sort_values(["partition", "estimate", "session_id"]).reset_index(drop=True)
for (p, e), g in S.groupby(["partition", "estimate"]): assert (g.session_id.values == E.session_id.values).all() and (g.y.values == y).all(), (p, e)
B, SUM, folds = common.summarize(S, y)
inv = {e: (f, s) for f, d in FAM.items() for s, e in d.items()}
SUM["representation"] = SUM.estimate.map(lambda e: inv[e][0]); SUM["sensor"] = SUM.estimate.map(lambda e: inv[e][1])
SUM["rank_in_representation"] = SUM.groupby("representation").ten_foldmean_f1_mean.rank(ascending=False, method="min").astype(int)
cols = ["representation", "sensor", "estimate", "ten_foldmean_f1_mean", "f1_ci_lo", "f1_ci_hi", "ten_foldmean_f1_min", "ten_foldmean_f1_max",
        "ten_pooled_f1_mean", "ten_foldmean_acc_mean", "acc_ci_lo", "acc_ci_hi", "primary_foldmean_f1", "primary_pooled_f1", "rank_in_representation"]
order = list(FAM)
SUM = SUM[cols].sort_values(["representation", "rank_in_representation"], key=lambda c: c.map(order.index) if c.name == "representation" else c)
SUM.to_csv(f"{D}/b5_summary.csv", index=False)
R = SUM[SUM.representation != "probe_imagenet_rgb"].pivot(index="representation", columns="sensor", values="rank_in_representation").loc[order[:-1], SENS]
R["order_best_to_worst"] = [" > ".join(SUM[(SUM.representation == r)].sort_values("rank_in_representation").sensor) for r in R.index]
R["same_order_as_pipeline_fixed"] = [R.loc[r, "order_best_to_worst"] == R.loc["pipeline_fixed", "order_best_to_worst"] for r in R.index]
R["best_sensor"] = [SUM[(SUM.representation == r) & (SUM.rank_in_representation == 1)].sensor.iloc[0] for r in R.index]
R.reset_index().to_csv(f"{D}/b5_ranking.csv", index=False)
rows = []
for fam in order[:-1]:
    for a, b in itertools.combinations(SENS, 2):
        r = common.contrast(folds, FAM[fam][a], FAM[fam][b], common.PARTS, S, y, fr)
        r.update(representation=fam, sensor_a=a, sensor_b=b, rule=common.interval_rule(r["d_f1_ci_lo_pp"], r["d_f1_ci_hi_pp"])); rows.append(r)
C = pd.DataFrame(rows); C = C[["representation", "sensor_a", "sensor_b"] + [c for c in C.columns if c not in ("representation", "sensor_a", "sensor_b")]]
C.to_csv(f"{D}/b5_contrasts.csv", index=False)
print(SUM[["representation", "sensor", "ten_foldmean_f1_mean", "f1_ci_lo", "f1_ci_hi", "rank_in_representation"]].round(3).to_string(index=False))
print(R.to_string())
