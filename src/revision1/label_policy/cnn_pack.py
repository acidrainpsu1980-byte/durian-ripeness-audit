"""RA3: pack the knock-CNN refits of cnn_label.py into recording-level probabilities, with identity controls.

usage (same directory as cnn_label.py): python cnn_pack.py OUTDIR PACKDIR [SHIPPED_GPU_DIR]
For every variant and every partition (five outer folds merged) or the three held-out batches (merged): knock probabilities ->
mean per recording (all recordings that have knocks; float64 mean of the float32 knock probabilities, as in the package).
Writes PACKDIR/cnn_recording_probs.parquet (variant, split = p0..p9 | lobo, file, n_knocks, p_Unripe, p_Ripe, p_Overripe) and
PACKDIR/cnn_identity.json: max |diff| between the 'none' refits and the shipped GPU fits (SHIPPED_GPU_DIR/cnn_<partition>_outer_<k>.npy
= intermediate_v14/cnn of the package), knock level. Training/test knock counts of every fit are in the cnn_label.py logs (shipped as logs/cnn_lane*.log.txt).
"""
import os, sys, json, glob, hashlib
import numpy as np, pandas as pd
out, pack = sys.argv[1], sys.argv[2]; ship = sys.argv[3] if len(sys.argv) > 3 else None
knock = pd.read_parquet("features_sound_knocks.parquet")[["file", "Maturity_Stage"]]
PC = ["p_Unripe", "p_Ripe", "p_Overripe"]; rows = []; ident = {}; B = ["Immature", "Mature", "Overmature"]
for vdir in sorted(glob.glob(f"{out}/*")):
    v = os.path.basename(vdir)
    groups = {"lobo": [f"{vdir}/cnn_lobo_{b}.npy" for b in B]}
    groups.update({f"p{i}": [f"{vdir}/cnn_p{i}_outer_{k}.npy" for k in range(5)] for i in range(10)})
    for sp, files in groups.items():
        if not all(os.path.exists(f) for f in files): assert not any(os.path.exists(f) for f in files), (v, sp); continue
        P = np.full((len(knock), 3), np.nan)
        for f in files:
            a = np.load(f); m = ~np.isnan(a[:, 0]); assert np.isnan(P[m, 0]).all(); P[m] = a[m]
            if ship and v == "none" and sp != "lobo":
                r = np.load(f"{ship}/{os.path.basename(f)}"); assert (np.isnan(r[:, 0]) == np.isnan(a[:, 0])).all()
                ident[os.path.basename(f)] = float(np.nanmax(np.abs(r - a)))
        assert not np.isnan(P).any(), (v, sp)
        t = pd.DataFrame(P, columns=PC); t["file"] = knock.file.values
        g = t.groupby("file")[PC].mean(); g["n_knocks"] = t.groupby("file").size(); g = g.reset_index(); g.insert(0, "split", sp); g.insert(0, "variant", v)
        rows.append(g)
os.makedirs(pack, exist_ok=True)
R = pd.concat(rows, ignore_index=True)
if os.environ.get("CNN_PACK_SEED"): R.insert(0, "seed", int(os.environ["CNN_PACK_SEED"]))     # seed diagnostic: one OUTDIR per seed
R.to_parquet(f"{pack}/cnn_recording_probs.parquet", index=False)
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()
json.dump({"none_vs_shipped_gpu_knock_max_abs_diff": ident, "max": max(ident.values()) if ident else None, "n_fits_compared": len(ident),
           "input_md5": {f: md5(f) for f in ["mels.npy", "features_sound_knocks.parquet", "rec2_meta.parquet", "partitions.csv", "file_label_common.csv"]},
           "groups": int(R.groupby(["variant", "split"]).ngroups)}, open(f"{pack}/cnn_identity.json", "w"), indent=1)
print("packed", R.groupby(["variant", "split"]).ngroups, "groups; identity max", max(ident.values()) if ident else None)
