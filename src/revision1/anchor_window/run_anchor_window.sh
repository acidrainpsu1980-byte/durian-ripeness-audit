#!/usr/bin/env bash
# Revision 1, RA1 (docs/ANALYSIS_PLAN_revision1.md): regenerate every table of results/revision1/anchor_window from the fits made on
# the GPU host (host_fits/, seed_fits/; host_fit.sh, host_seed_control.sh) and compare with the shipped tables. About 50 min on 4 cores.
#   usage (repo root): src/revision1/anchor_window/run_anchor_window.sh [OUT] [IN]
#     OUT  output directory, removed first (default results_repro/revision1/anchor_window)
#     IN   directory holding host_fits/, seed_fits/, controls/ and DEVIATIONS.md (default results/revision1/anchor_window); if IN also
#          holds the tables, the regenerated ones are compared with them and the script stops at the first difference above 1e-9
# Steps: (1) W0 with the shipped knock-CNN / probe inputs through the revision-1 code against the shipped results of rounds 1-7 (must be
# identical); (2) rounds 1-7 under W0 and W1 from the host fits (run_window.sh); (3) tables, seed control, RESULTS_SUMMARY.md.
set -euo pipefail
cd "$(dirname "$0")/../../.."
O=${1:-results_repro/revision1/anchor_window}; IN=${2:-results/revision1/anchor_window}; HERE=src/revision1/anchor_window
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONWARNINGS=ignore DURIAN_INTERMEDIATE=intermediate_common EMB_MOBILENET=intermediate_common/rgb/emb_mobilenetv2.npy
CMP="python src/audit/compare_tables.py"
[ "$(cd "$IN" && pwd)" != "$(mkdir -p "$O" && cd "$O" && pwd)" ] || { echo "OUT must differ from IN"; exit 2; }
rm -rf "$O"; mkdir -p "$O"; cp -R $IN/host_fits $IN/seed_fits $IN/controls $O/; cp $IN/DEVIATIONS.md $O/ 2>/dev/null || true
rm -f $O/controls/W0_shipped_inputs_compare.log $O/controls/clean_rerun_mac_compare.log
echo "[1/3] W0 with the shipped inputs against the shipped rounds 1-7"
bash $HERE/run_window.sh W0 $O/_W0_shipped shipped > $O/_W0_shipped.log
cp $O/_W0_shipped/compare_with_shipped.log $O/controls/W0_shipped_inputs_compare.log; rm -rf $O/_W0_shipped $O/_W0_shipped.log
echo "[2/3] rounds 1-7 under W0 and W1 from the host fits"
for W in W0 W1; do
  bash $HERE/run_window.sh $W $O/$W $O/host_fits/$W > $O/run_window_$W.log
  rm -rf $O/$W/v21/cnn $O/$W/round4/cnn $O/$W/round5/ft $O/run_window_$W.log       # copies of host_fits/ and of the shipped networks
done
echo "[3/3] tables, seed control, summary"
python $HERE/summarize.py $O > /dev/null
python $HERE/seed_control.py $O > /dev/null
python $HERE/endpoint_prediction_changes.py $O > /dev/null
python $HERE/write_summary.py $O > /dev/null
if [ -f $IN/anchor_counts.csv ]; then
  echo "[check] regenerated tables against $IN"
  { $CMP $IN $O "*.csv"
    for W in W0 W1; do for r in v21 round2 round3 round4 round5 round6 round7; do $CMP $IN/$W/$r $O/$W/$r "*.csv" "*.parquet"; done; done
    for f in wording_rule.json RESULTS_SUMMARY.md $(cd $IN && ls W*/*/*.json); do cmp $IN/$f $O/$f && echo "identical $f"; done; } | tee $O/controls/clean_rerun_mac_compare.log
fi
echo "done: $O"
