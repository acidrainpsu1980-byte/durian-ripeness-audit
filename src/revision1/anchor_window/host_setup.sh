#!/usr/bin/env bash
# Revision 1, RA1: build the working copy of the package and the knock-CNN work directory on the GPU host and verify the inputs.
# usage: host_setup.sh KIT_TGZ ROOT MELS_SRC_DIR     (ROOT = ~/durian_rev1/anchor; MELS_SRC_DIR holds mels.npy and rec2_meta.parquet)
set -euo pipefail
TGZ=$(realpath "$1"); ROOT=$2; SRC=$3
mkdir -p "$ROOT/kit" "$ROOT/sound/handoff" "$ROOT/logs"
tar xzf "$TGZ" -C "$ROOT/kit"
cd "$ROOT/sound"
cp "$ROOT/kit/intermediate_v14/features_sound_knocks.parquet" .
[ -f handoff/mels.npy ] || cp "$SRC/mels.npy" handoff/mels.npy
cp "$SRC/rec2_meta.parquet" handoff/rec2_meta.parquet
python "$ROOT/kit/src/common_label/prepare_sound_cnn_inputs.py"          # derives handoff/file_label_common.csv, exclude_recordings.txt from the package data
mkdir -p "$ROOT/kit/work/raw"; ln -sfn "$ROOT/sound" "$ROOT/kit/work/raw/sound"
CNN_THREADS=3 OMP_NUM_THREADS=3 python "$ROOT/kit/src/revision1/anchor_window/verify_sound_inputs.py" "$ROOT/kit" "$ROOT/logs/verify_sound_inputs.json"
