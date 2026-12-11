"""Revision 2, N2, descriptive addition NOT in the plan (written after the N2 results were seen; results/revision2/DEVIATIONS.md):
where does the within-date gain of T+RGB over T come from?  Reads results/revision2/n2_within_date_rgb_masked/oof_predictions.parquet.
Outputs (same folder): posthoc_accuracy_ten_dates.csv (accuracy on the Ripe/Overripe sessions and on the Unripe sessions of the ten
multi-class dates, mean/min/max over the ten partitions) and posthoc_recall_by_date_class.csv (share of sessions predicted
correctly per capture date and class, mean over the ten partitions).
usage (repo root): python src/revision2/n2_posthoc_localization.py
"""
import os
import pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
D = os.path.join(os.environ.get("REV2_OUT", os.path.join(ROOT, "results", "revision2")), "n2_within_date_rgb_masked")
P = pd.read_parquet(f"{D}/oof_predictions.parquet")
multi = P[(P.model == "T") & (P.partition == "p0")].groupby("date").y.nunique(); md = multi[multi > 1].index
Q = P[P.date.isin(md)].copy(); Q["ok"] = Q.pred == Q.y; nm = Q.model.nunique() * 10
rows = []
for name, k in [("Ripe/Overripe sessions of the ten multi-class dates", Q.y > 0), ("Unripe sessions of the ten multi-class dates", Q.y == 0)]:
    t = Q[k].groupby(["model", "partition"]).ok.mean().groupby("model").agg(["mean", "min", "max"]).reset_index()
    t.insert(0, "n_sessions", int(k.sum() / nm)); t.insert(0, "subset", name); rows.append(t)
pd.concat(rows).rename(columns={"mean": "accuracy_mean", "min": "accuracy_min", "max": "accuracy_max"}).to_csv(f"{D}/posthoc_accuracy_ten_dates.csv", index=False)
t = Q.groupby(["date", "y", "model"]).ok.agg(["mean", "size"]).reset_index(); t["n_sessions"] = (t["size"] / 10).astype(int)
t = t.pivot_table(index=["date", "y", "n_sessions"], columns="model", values="mean").reset_index()
t["class"] = t.y.map({0: "Unripe", 1: "Ripe", 2: "Overripe"}); t.drop(columns="y").to_csv(f"{D}/posthoc_recall_by_date_class.csv", index=False)
print(pd.read_csv(f"{D}/posthoc_accuracy_ten_dates.csv").round(3).to_string())
