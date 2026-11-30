#!/usr/bin/env bash
# Revision 1, RA1 (docs/ANALYSIS_PLAN_revision1.md): rounds 1-7 under one intake-anchor window, from the repository root.
#   usage: src/revision1/anchor_window/run_window.sh W0|W1 OUT SRC
#     W0 = registered rule (days <= 4), W1 = strict window 0..4 with the uncertain-date sessions isolated
#     OUT = output directory (OUT/v21, OUT/round2 ... OUT/round7; removed first)
#     SRC = "shipped": the knock-CNN / embedding-probe inputs shipped in results/ (only meaningful with W0; the run is then compared
#           with the shipped tables and must be identical, which shows that the revision-1 switches leave the registered analysis
#           unchanged); or a directory written on the GPU host by host_fit.sh for the same window (SRC/v21, SRC/round2, ...).
# Mirrors the ANCHOR block of run_all.sh; every classical / score-level step is recomputed here (about 30 min on 4 cores).
set -euo pipefail
W=$1; O=$2; SRC=$3
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONWARNINGS=ignore DURIAN_INTERMEDIATE=intermediate_common EMB_MOBILENET=intermediate_common/rgb/emb_mobilenetv2.npy
export DURIAN_ANCHOR_WINDOW=$W
CMP="python src/audit/compare_tables.py"
rm -rf "$O"; mkdir -p "$O"; V=$O/v21; O2=$O/round2; O3=$O/round3; O4=$O/round4; O5=$O/round5; O6=$O/round6; O7=$O/round7
mkdir -p $V $O2 $O3 $O4 $O5 $O6 $O7
if [ "$SRC" = "shipped" ]; then S1=results/v21; S2=results/round2; S4=results/round4; S5=results/round5; S6=results/round6; S7=results/round7
else S1=$SRC/v21; S2=$SRC/round2; S4=$SRC/round4; S5=$SRC/round5; S6=$SRC/round6; S7=$SRC/round7; export ROUND7_REF_VALUES=free; fi
echo "[round 1] window $W, inputs $SRC -> $V"
python src/anchor_physics/prepare.py anchors $V > $O/prepare.log
cp results/v21/physics_*.parquet $V/                                  # physics features do not read the anchor set
python src/anchor_physics/anchor_sens.py $V draws > /dev/null
if [ "$SRC" != "shipped" ]; then                                      # the host must have used the same anchor table and draws
  cmp $V/anchor_sessions.csv $S1/anchor_sessions.csv; cmp $V/anchor_recordings.txt $S1/anchor_recordings.txt; cmp $V/anchor_draws.csv $S1/anchor_draws.csv
  if [ "$W" = "W1" ]; then cmp $V/uncertain_recordings.txt $S1/uncertain_recordings.txt; fi
fi
mkdir -p $V/cnn; cp -R results/v21/cnn/M0 results/v21/cnn/M0_weights results/v21/cnn/M2 $V/cnn/   # M0 and M2 networks do not read the anchor set (shipped fits)
cp -R $S1/cnn/M1 $S1/cnn/M1_weights $S1/cnn/M1_outer $V/cnn/                                       # anchored M1 networks of this window
cp $S1/lobo_cnn_sessions.parquet $S1/anchor_sens_cnn.parquet $S1/cnn_controls.json $V/
python src/anchor_physics/lobo_classical.py $V > $O/lobo_classical.log
python src/anchor_physics/baselines.py $V > /dev/null
python src/anchor_physics/within_batch.py $V > /dev/null
python src/anchor_physics/anchor_sens.py $V classical > /dev/null
python src/anchor_physics/evaluate.py $V > /dev/null
echo "[rounds 2-3]"
cp $S2/cnn_sessions.parquet $O2/
ROUND_V21=$V ROUND2_DIR=$O2 python src/anchor_physics/round2.py classical > /dev/null
ROUND_V21=$V ROUND2_DIR=$O2 python src/anchor_physics/round2.py evaluate > /dev/null
ROUND_V21=$V ROUND2_DIR=$O2 ROUND3_DIR=$O3 python src/anchor_physics/round3.py evaluate > /dev/null
echo "[round 4]"
cp -R $S4/cnn $O4/
ROUND_V21=$V ROUND4_DIR=$O4 python src/anchor_physics/round4.py classical > /dev/null
ROUND_V21=$V ROUND4_DIR=$O4 python src/anchor_physics/round4.py evaluate > /dev/null
echo "[rounds 5-6]"
cp $S5/probe_sessions.parquet $S5/batch_decodability.csv $O5/; cp -R results/round5/ft $O5/      # A1ft: training and test knocks do not depend on the window (a1ft_index_sets.json)
if [ -f $S5/a1ft_index_sets.json ]; then cp $S5/a1ft_index_sets.json $O5/; fi
cp $S6/probe_sessions_with_intake.parquet $O6/
export ROUND_V21=$V ROUND4_DIR=$O4 ROUND5_DIR=$O5 ROUND6_DIR=$O6
python src/foundation/round5.py evaluate > /dev/null
python src/foundation/posthoc_shift.py > /dev/null
python src/foundation/posthoc_auc_ci.py > /dev/null
python src/foundation/round5.py evaluate6 > /dev/null
python src/foundation/per_batch_ci.py > /dev/null
echo "[round 7]"
cp $S7/rta_sessions.parquet $S7/fit7_identity_check.json $S7/batch_decodability_centred.csv $O7/
ROUND7_DIR=$O7 python src/foundation/round7.py evaluate7 > /dev/null
ROUND7_IN=$O7 python src/foundation/posthoc_oracle_headroom.py $O7 > /dev/null
if [ "$SRC" = "shipped" ] && [ "$W" = "W0" ]; then
  echo "[check] W0 with the shipped inputs against the shipped tables (must be identical)"
  { $CMP results/v21 $V "*.csv" "*.parquet"; cmp results/v21/anchor_recordings.txt $V/anchor_recordings.txt
    $CMP results/round2 $O2 "*.csv" "*.parquet"; $CMP results/round3 $O3 "*.csv"; $CMP results/round4 $O4 "*.csv" "*.parquet"
    $CMP results/round5 $O5 "*.csv"; $CMP results/round6 $O6 "*.csv"; $CMP results/round7 $O7 "*.csv"
    for f in v21/leakage_audit.json round2/leakage_audit.json round3/leakage_audit.json round4/audit_and_cost.json round5/audit.json round6/audit.json round7/audit.json; do
      cmp results/$f $O/$f && echo "identical $f"; done; } | tee $O/compare_with_shipped.log
fi
echo "done: window $W -> $O"
