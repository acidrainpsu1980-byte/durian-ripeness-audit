#!/bin/bash
# REVISION 1, RA2 (docs/ANALYSIS_PLAN_revision1.md): empirical optimal batch-specific thresholds. ~3 min on 4 threads, CPU only.
# usage (repo root): bash src/revision1/run_oracle.sh [OUT_DIR]        (default results/revision1/oracle_threshold)
#   1. reruns the shipped v2.3.0 calculation and compares it with results/round7 (must be identical)
#   2. batchwise and joint optima with both constant-class boundaries, bootstrap with re-optimization, contrasts, brute-force checks
#   3. RESULTS_SUMMARY.md from the tables
# With another OUT_DIR the regenerated tables are compared with the shipped results/revision1/oracle_threshold.
set -euo pipefail
OUT=${1:-results/revision1/oracle_threshold}; REF=results/revision1/oracle_threshold
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONWARNINGS=ignore DURIAN_INTERMEDIATE=${DURIAN_INTERMEDIATE:-intermediate_common}
mkdir -p "$OUT/shipped_rerun"
python src/foundation/posthoc_oracle_headroom.py "$OUT/shipped_rerun" > /dev/null
python src/audit/compare_tables.py results/round7 "$OUT/shipped_rerun" "posthoc_oracle_headroom*.csv"
python src/revision1/oracle_thresholds.py "$OUT"
python src/revision1/oracle_report.py "$OUT"
if [ "$OUT" != "$REF" ] && [ -d "$REF" ]; then
  python src/audit/compare_tables.py "$REF" "$OUT" "*.csv" "shipped_rerun/*.csv"
  cmp "$REF/RESULTS_SUMMARY.md" "$OUT/RESULTS_SUMMARY.md" && cmp "$REF/verification.json" "$OUT/verification.json" && echo "RESULTS_SUMMARY.md and verification.json identical"
fi
