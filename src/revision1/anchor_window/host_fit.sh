#!/usr/bin/env bash
# Revision 1, RA1 (docs/ANALYSIS_PLAN_revision1.md): every fit of rounds 1-7 whose inputs depend on the intake-anchor set, for one
# window, on the GPU host. Run from the package root (the kit), conda env durian-fm active.
#   usage: SOUND_DIR=<knock-CNN work dir> R5_EMB=<round-5 embeddings> src/revision1/anchor_window/host_fit.sh W0|W1 OUTROOT
#   -> OUTROOT/<W>/v21, round2, round4, round5, round6, round7 (inputs of run_window.sh) and OUTROOT/<W>/logs
# Knock CNNs are trained on the GPU (CNN_DEVICE=cuda, deterministic cuDNN, one fit at a time); AdaBN / logit-shift re-application of
# the shipped networks and the embedding probes run on the CPU (4 threads). Nothing is scored here: the scripts print sizes, run times
# and identity checks only.
set -euo pipefail
W=$1; KIT=$(pwd); O=$(realpath -m "$2")/$W; SND=${SOUND_DIR:?}; : "${R5_EMB:?}"
export DURIAN_ANCHOR_WINDOW=$W PYTHONWARNINGS=ignore DURIAN_INTERMEDIATE=intermediate_common
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
rm -rf "$O"; mkdir -p $O/v21/cnn $O/round2 $O/round4/cnn $O/round5 $O/round6 $O/round7 $O/logs
V=$O/v21; LOG=$O/logs
t0=$(date +%s); stamp() { echo "[$(( $(date +%s) - t0 ))s] $*"; }

# ---- round 1: anchor table, draws; M0 and M2 networks do not read the anchor set (shipped copies)
python src/anchor_physics/prepare.py anchors $V > $LOG/prepare.log
cp results/v21/physics_*.parquet $V/
python src/anchor_physics/anchor_sens.py $V draws > $LOG/draws.log
cp -R results/v21/cnn/M0 results/v21/cnn/M0_weights results/v21/cnn/M2 $V/cnn/
stamp "anchors: $(wc -l < $V/anchor_recordings.txt) anchor recordings"

# ---- round 1: knock CNN M1 (anchored mel standardization), LOBO with weights and the primary partition; GPU
( cd $SND; export CNN_DEVICE=cuda CNN_THREADS=1 OMP_NUM_THREADS=1 CNN_NORM=anchor CNN_ANCHOR_FILE=$V/anchor_recordings.txt
  CNN_OUT_DIR=$V/cnn/M1 CNN_SAVE_WEIGHTS=$V/cnn/M1_weights python $KIT/src/common_label/cnn_common.py lobo:Immature lobo:Mature lobo:Overmature > $LOG/cnn_M1.log 2>&1
  CNN_OUT_DIR=$V/cnn/M1_outer python $KIT/src/common_label/cnn_common.py outer:0 outer:1 outer:2 outer:3 outer:4 > $LOG/cnn_M1_outer.log 2>&1 )
stamp "M1 fits done"

# ---- round 1 post hoc adaptation of the shipped M0 networks (M3 logit shift, M4 EM, M5/M6 AdaBN), M1 anchor sensitivity; round-2 AdaBN; CPU
( cd $SND; export CNN_THREADS=3 OMP_NUM_THREADS=3 ANCHOR_OUT=$V CUDA_VISIBLE_DEVICES=""
  python $KIT/src/anchor_physics/cnn_adapt.py $KIT > $LOG/cnn_adapt.log 2>&1
  python $KIT/src/anchor_physics/cnn_anchor_sens.py $KIT > $LOG/cnn_anchor_sens.log 2>&1
  ROUND2_DIR=$O/round2 python $KIT/src/anchor_physics/round2_cnn.py $KIT > $LOG/round2_cnn.log 2>&1 )
stamp "post hoc adaptation and round-2 AdaBN done"

# ---- round 4: fruit-specific baseline networks K1-K6 (LOBO and primary partition); GPU
JOBS="lobo:Immature lobo:Mature lobo:Overmature outer:0 outer:1 outer:2 outer:3 outer:4"
( cd $SND; export CNN_DEVICE=cuda CNN_THREADS=1 OMP_NUM_THREADS=1 ROUND_V21=$V
  for h in current baseline concat paired change; do
    PAIRED_HEAD=$h python $KIT/src/anchor_physics/paired_cnn.py $KIT $O/round4/cnn/$h $JOBS > $O/round4/cnn/$h.log 2>&1
  done
  PAIRED_HEAD=paired PAIRED_SHUFFLE=1 python $KIT/src/anchor_physics/paired_cnn.py $KIT $O/round4/cnn/shuffle $JOBS > $O/round4/cnn/shuffle.log 2>&1 )
stamp "round-4 fits done"

# ---- rounds 5-7: frozen-embedding probes (fit, batch decodability on intake units, fit6 with intake rows, fit7); CPU
export ROUND_V21=$V ROUND4_DIR=$O/round4 ROUND5_DIR=$O/round5 ROUND6_DIR=$O/round6 ROUND7_DIR=$O/round7 CUDA_VISIBLE_DEVICES=""
python src/foundation/round5.py fit > $LOG/round5_fit.log 2>&1;        stamp "round-5 fit done"
python src/foundation/round5.py diagnose > $LOG/round5_diagnose.log 2>&1; stamp "round-5 diagnose done"
python src/foundation/round5.py fit6 > $LOG/round6_fit6.log 2>&1;      stamp "round-6 fit6 done"
python src/foundation/round7.py fit7 > $LOG/round7_fit7.log 2>&1;      stamp "round-7 fit7 done"
# ---- A1ft (BEATs fine-tuning, round 5): training and test knock sets under this window (no fit)
python src/revision1/anchor_window/a1ft_index_check.py $KIT $V $O/round5/a1ft_index_sets.json > $LOG/a1ft_index.log 2>&1
python - <<EOF > $LOG/versions.txt
import sys, torch, sklearn, numpy, pandas, scipy, pyarrow
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda, "| cudnn", torch.backends.cudnn.version(),
      "| scikit-learn", sklearn.__version__, "| numpy", numpy.__version__, "| pandas", pandas.__version__, "| scipy", scipy.__version__, "| pyarrow", pyarrow.__version__)
EOF
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >> $LOG/versions.txt || true
( cd $KIT && find src -name "*.py" -o -name "*.sh" | sort | xargs md5sum ) > $LOG/src_md5.txt
stamp "done: window $W -> $O"
