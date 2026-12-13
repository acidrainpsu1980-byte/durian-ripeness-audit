#!/usr/bin/env bash
# Revision 2b (docs/ANALYSIS_PLAN_revision2b.md, tag prereg-revision2b): regenerate the tables of
# results/revision2b/dates_sensitivity into results_repro/revision2b (override REV2B_REPRO) and compare them with the
# shipped tables (max |diff| <= 1e-9).  About 35 min on one core group (OMP_NUM_THREADS=4); no sensor model is refitted.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONWARNINGS=ignore DURIAN_INTERMEDIATE=intermediate_common EMB_MOBILENET=intermediate_common/rgb/emb_mobilenetv2.npy
S=results/revision2b; O=${REV2B_REPRO:-results_repro/revision2b}
rm -rf "$O"; mkdir -p "$O"; export REV2B_OUT=$O
python src/revision2b/dates_sensitivity.py > "$O/run.log"
python src/audit/compare_tables.py $S/dates_sensitivity "$O/dates_sensitivity" "*.csv" "*.parquet"
echo "[REV2B] all revision-2b tables identical to the shipped ones"
