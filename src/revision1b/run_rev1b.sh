#!/usr/bin/env bash
# Revision 1b (docs/ANALYSIS_PLAN_revision1b.md, tag prereg-revision1b), analyses B1-B4: regenerate every table of
# results/revision1b/{b1_metadata,b2_beyond_timing,b2_lodo,b2_date_probe,b3_ripe_overripe,b4_elapsed} into
# results_repro/revision1b (override REV1B_REPRO) and compare with the shipped tables (max |diff| <= 1e-9).
# Default: B3 is evaluated from the shipped within-batch fits (results/revision1b/b3_ripe_overripe/fits; ~25 min in total on 4 cores).
#   REV1B_REFIT=1  also refits the 200 within-batch two-class classical candidate sets of B3 (b3_fits.py, ~8 min with 6 workers)
#                  and compares them with the shipped fits.
# No knock CNN is retrained: B2 and B3 use the shipped outer and fold-pair knock-CNN predictions (intermediate_v14).
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONWARNINGS=ignore DURIAN_INTERMEDIATE=intermediate_common EMB_MOBILENET=intermediate_common/rgb/emb_mobilenetv2.npy
S=results/revision1b; O=${REV1B_REPRO:-results_repro/revision1b}; D=src/revision1b; CMP="python src/audit/compare_tables.py"
rm -rf "$O"; mkdir -p "$O"; export REV1B_OUT=$O
python $D/b1_metadata.py > "$O/b1.log"
$CMP $S/b1_metadata "$O/b1_metadata" "*.csv" "*.parquet"
python $D/b2_beyond_timing.py > "$O/b2.log"
$CMP $S/b2_beyond_timing "$O/b2_beyond_timing" "*.csv" "*.parquet"
python $D/b2_lodo.py > "$O/b2_lodo.log"
$CMP $S/b2_lodo "$O/b2_lodo" "*.csv" "*.parquet"
python $D/b2_date_probe.py > "$O/b2_date_probe.log"
$CMP $S/b2_date_probe "$O/b2_date_probe" "*.csv"
if [ "${REV1B_REFIT:-0}" = "1" ]; then
  python $D/b3_fits.py ${REV1B_JOBS:-6} > "$O/b3_fits.log" 2>&1
  $CMP $S/b3_ripe_overripe/fits "$O/b3_ripe_overripe/fits" "*.parquet"
  B3_FITS=$O/b3_ripe_overripe/fits python $D/b3_evaluate.py > "$O/b3.log"
else
  B3_FITS=$S/b3_ripe_overripe/fits python $D/b3_evaluate.py > "$O/b3.log"
fi
$CMP $S/b3_ripe_overripe "$O/b3_ripe_overripe" "*.csv" "*.parquet"
python $D/b4_elapsed.py > "$O/b4.log"
$CMP $S/b4_elapsed "$O/b4_elapsed" "*.csv" "*.parquet"
python $D/write_summary.py "$O" > /dev/null
cmp $S/RESULTS_SUMMARY_B1-B4.md "$O/RESULTS_SUMMARY_B1-B4.md" && echo "ok       RESULTS_SUMMARY_B1-B4.md identical"
echo "[REV1B] all revision-1b tables identical to the shipped ones"
