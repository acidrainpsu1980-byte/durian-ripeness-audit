"""Revision 1, RA1: verify a knock-CNN work directory (log-mel array, knock table, fold table, exclusion list, recording labels)
against the package before any refit. Nothing is trained.

usage (from the work directory; the package root as argument):  python <repo>/src/revision1/anchor_window/verify_sound_inputs.py <repo> OUT.json
Checks
  knock table      ./features_sound_knocks.parquet is byte-identical to <repo>/intermediate_v14/features_sound_knocks.parquet
  labels, exclude  ./handoff/file_label_common.csv and exclude_recordings.txt equal what prepare_sound_cnn_inputs.py derives from <repo>/data
  folds            rec2_meta.fold_fruit equals partition p0 of <repo>/src/nested_selection/partitions.csv for every recording, and the
                   test rows of the shipped primary-partition predictions (<repo>/intermediate_v14/cnn_cpu_p0) are the rows of fold k
  log-mel array    the shipped networks re-applied to ./handoff/mels.npy reproduce the shipped knock probabilities:
                   models/primary_p0/cnn_common_outer_k.pt vs intermediate_v14/cnn_cpu_p0, results/v21/cnn/M0_weights and M1_weights
                   (LOBO; M1 with the shipped anchor recordings) vs results/v21/cnn/M0 and M1
"""
import os, sys, json, hashlib
import numpy as np, pandas as pd, torch, torch.nn as nn
REPO = os.path.abspath(sys.argv[1]); OUTJ = sys.argv[2]
torch.set_num_threads(int(os.environ.get("CNN_THREADS", "3")))
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()
res = {"mels_md5": md5("handoff/mels.npy"), "rec2_meta_md5": md5("handoff/rec2_meta.parquet")}
res["knock_table_identical"] = md5("features_sound_knocks.parquet") == md5(f"{REPO}/intermediate_v14/features_sound_knocks.parquet")
knock = pd.read_parquet("features_sound_knocks.parquet"); MELS = np.load("handoff/mels.npy"); rec2 = pd.read_parquet("handoff/rec2_meta.parquet")
res["n_knocks"] = int(len(knock)); res["mels_shape"] = list(MELS.shape); assert len(knock) == len(MELS)
# labels and exclusion list re-derived from the package data (as prepare_sound_cnn_inputs.py)
man = pd.read_csv(f"{REPO}/data/sound_recording_manifest.csv"); lab = pd.read_csv(f"{REPO}/data/session_labels_common.csv").set_index("session_id").label_common
y = man.set_index("file").reindex(rec2.file).session_id.map(lab).map({"Unripe": 0, "Ripe": 1, "Overripe": 2}); assert y.notna().all()
fl = pd.read_csv("handoff/file_label_common.csv")
res["file_labels_identical"] = bool((fl.file.values == rec2.file.values).all() and (fl.iloc[:, 1].values == y.astype(int).values).all())
res["exclude_identical"] = open("handoff/exclude_recordings.txt").read().split() == open(f"{REPO}/data/sound_exclude_wrong_session.txt").read().split()
# folds
part = pd.read_csv(f"{REPO}/src/nested_selection/partitions.csv").set_index("fruit_id")["p0"]
fid = rec2.fruit_id.astype(float).astype(int).values
res["fold_fruit_equals_p0"] = bool((part.reindex(fid).values == rec2.fold_fruit.values).all())
kf = knock.file.map(rec2.set_index("file")["fold_fruit"]).values.astype(int)


class Net(nn.Module):                      # identical to src/common_label/cnn_common.py
    def __init__(s, nc=3):
        super().__init__()
        ch = [1, 16, 32, 64, 96]
        s.blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(ch[i], ch[i+1], 3, padding=1), nn.BatchNorm2d(ch[i+1]), nn.ReLU(),
                                                nn.Conv2d(ch[i+1], ch[i+1], 3, padding=1), nn.BatchNorm2d(ch[i+1]), nn.ReLU(),
                                                nn.MaxPool2d(2)) for i in range(4)])
        s.drop = nn.Dropout(0.3); s.fc = nn.Linear(ch[-1], nc)

    def forward(s, x):
        for b in s.blocks: x = b(x)
        return s.fc(s.drop(x.mean((2, 3))))


def reapply(pt, M, te):
    ck = torch.load(pt, map_location="cpu"); net = Net(); net.load_state_dict(ck["state_dict"]); net.eval()
    X = torch.tensor((M[te] - ck["mel_mean"]) / ck["mel_std"]).unsqueeze(1)
    with torch.no_grad(): return np.concatenate([torch.softmax(net(X[i:i+512]), 1).numpy() for i in range(0, len(te), 512)])


d = {}; ok_fold = True
for k in range(5):
    ref = np.load(f"{REPO}/intermediate_v14/cnn_cpu_p0/cnn_common_outer_{k}.npy"); te = np.flatnonzero(~np.isnan(ref[:, 0]))
    ok_fold &= bool((np.flatnonzero(kf == k) == te).all())
    d[f"primary_p0_outer_{k}"] = float(np.abs(reapply(f"{REPO}/models/primary_p0/cnn_common_outer_{k}.pt", MELS, te) - ref[te]).max())
res["shipped_test_rows_equal_fold_rows"] = ok_fold
bk = knock.Maturity_Stage.values; EXCL = set(open("handoff/exclude_recordings.txt").read().split()); keep = ~knock.file.isin(EXCL).values
anc = keep & knock.file.isin(set(open(f"{REPO}/results/v21/anchor_recordings.txt").read().split())).values
M1 = MELS.astype(np.float32, copy=True)                                      # CNN_NORM=anchor of cnn_common.py with the shipped (W0) anchors
for b in np.unique(bk):
    r = bk == b; m = M1[r & anc]; mu = m.mean(axis=(0, 2), keepdims=True); sd = m.std(axis=(0, 2), keepdims=True); sd[sd == 0] = 1.0; M1[r] = (M1[r] - mu) / sd
for b in ["Immature", "Mature", "Overmature"]:
    te = np.flatnonzero(bk == b)
    for v, M in [("M0", MELS), ("M1", M1)]:
        ref = np.load(f"{REPO}/results/v21/cnn/{v}/cnn_common_lobo_{b}.npy"); assert np.isfinite(ref[te]).all()
        d[f"{v}_lobo_{b}"] = float(np.abs(reapply(f"{REPO}/results/v21/cnn/{v}_weights/cnn_common_lobo_{b}.pt", M, te) - ref[te]).max())
res["reapply_max_abs_diff"] = d; res["reapply_max"] = max(d.values())
res["all_ok"] = bool(res["knock_table_identical"] and res["file_labels_identical"] and res["exclude_identical"] and res["fold_fruit_equals_p0"]
                     and res["shipped_test_rows_equal_fold_rows"] and res["reapply_max"] < 1e-5)
res["torch"] = torch.__version__; res["numpy"] = np.__version__
json.dump(res, open(OUTJ, "w"), indent=1); print(json.dumps(res, indent=1)); assert res["all_ok"]
