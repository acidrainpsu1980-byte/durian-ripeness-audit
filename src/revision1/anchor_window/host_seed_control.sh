#!/usr/bin/env bash
# Revision 1, RA1, exploratory addition (not in the plan): refit variability of the retrained knock CNNs behind the primary contrasts
# PA1 (round-1 M1), P1 and P2 (round-4 K1 = current, K4 = paired), LOBO fits only. Seeds 43-46 under each window; seed 42 is the
# main run (host_fit.sh). Same code, device and settings as host_fit.sh; only CNN_SEED differs.
#   usage: SOUND_DIR=... src/revision1/anchor_window/host_seed_control.sh FITROOT OUTROOT     (FITROOT/<W>/v21 from host_fit.sh)
set -euo pipefail
KIT=$(pwd); FIT=$(realpath "$1"); OUT=$(realpath -m "$2"); SND=${SOUND_DIR:?}; L="lobo:Immature lobo:Mature lobo:Overmature"
export PYTHONWARNINGS=ignore CNN_DEVICE=cuda CNN_THREADS=1 OMP_NUM_THREADS=1
rm -rf "$OUT"
for W in W0 W1; do for s in 43 44 45 46; do
  O=$OUT/$W/seed$s; mkdir -p $O; V=$FIT/$W/v21
  ( cd $SND; export CNN_SEED=$s
    CNN_NORM=anchor CNN_ANCHOR_FILE=$V/anchor_recordings.txt CNN_OUT_DIR=$O/M1 python $KIT/src/common_label/cnn_common.py $L > $O/M1.log 2>&1
    for h in current paired; do PAIRED_HEAD=$h ROUND_V21=$V python $KIT/src/anchor_physics/paired_cnn.py $KIT $O/$h $L > $O/$h.log 2>&1; done )
  echo "window $W seed $s done"
done; done
# size of the change in the round-4 input normalization constants (mean/SD over endpoint + intake knocks of the training fruits)
( cd $SND; python - <<PY > $OUT/round4_norm_constants.json
import json, numpy as np, pandas as pd
MELS = np.load("handoff/mels.npy"); knock = pd.read_parquet("features_sound_knocks.parquet")
EXCL = set(open("handoff/exclude_recordings.txt").read().split()); keep = ~knock.file.isin(EXCL).values
man = pd.read_csv("$KIT/data/sound_recording_manifest.csv").set_index("file"); sess = knock.file.map(man.session_id)
fruit = sess.str.split("_").str[0].astype(float).values; batch = knock.Maturity_Stage.values
_fy = pd.read_csv("handoff/file_label_common.csv").set_index("file").iloc[:, 0]; _new = knock.file.map(_fy)
yk = np.where(_new.notna(), _new.fillna(-1).values, knock.y.values).astype(int)
out = {}
for W in ["W0", "W1"]:
    A = pd.read_csv("$FIT/%s/v21/anchor_sessions.csv" % W); anc = set(A.session_id[A.anchor])
    is_base = keep & sess.isin(anc).values; fr = set(fruit[is_base]); is_ep = keep & ~sess.isin(anc).values & np.isin(fruit, list(fr))
    for b in ["Immature", "Mature", "Overmature"]:
        trf = batch != b; tr = np.flatnonzero(is_ep & trf & np.isin(yk, [1, 2])); base_tr = np.flatnonzero(is_base & trf); ref = np.concatenate([tr, base_tr])
        out["%s|lobo:%s" % (W, b)] = dict(n_train_endpoint_knocks=int(len(tr)), n_train_baseline_knocks=int(len(base_tr)), mel_mean=float(MELS[ref].mean()), mel_std=float(MELS[ref].std()))
print(json.dumps(out, indent=1))
PY
)
echo "seed control done -> $OUT"
