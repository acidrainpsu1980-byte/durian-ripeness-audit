#!/usr/bin/env bash
# Revision 2 (Reviewer 5, second round): regenerate the analyses of docs/ANALYSIS_PLAN_revision2.md into results_repro/revision2
# and compare them with results/revision2 (max |diff| <= 1e-9).  ~75 min on 8 cores (N1 ~12 min, N2 ~60 min); fits are single-threaded
# inside worker processes, so the results do not depend on OMP_NUM_THREADS.
# usage (repo root): bash src/revision2/run_rev2.sh [n_jobs]
set -euo pipefail
NJ="${1:-8}"
export DURIAN_INTERMEDIATE="${DURIAN_INTERMEDIATE:-intermediate_common}" REV2_OUT="$PWD/results_repro/revision2"
mkdir -p "$REV2_OUT"
python src/revision2/n1_within_batch_date_probe.py "$NJ" > "$REV2_OUT/n1.log" 2>&1
python src/revision2/n2_within_date_rgb_masked.py "$NJ" > "$REV2_OUT/n2.log" 2>&1
python src/revision2/n2_posthoc_localization.py > /dev/null
python src/audit/compare_tables.py results/revision2/n1_within_batch_date_probe "$REV2_OUT/n1_within_batch_date_probe" "*.csv"
python src/audit/compare_tables.py results/revision2/n2_within_date_rgb_masked "$REV2_OUT/n2_within_date_rgb_masked" "*.csv" "*.parquet"
echo "done: revision-2 tables are identical to the shipped ones"
