#!/usr/bin/env bash
# Revision 1b (docs/ANALYSIS_PLAN_revision1b.md), analyses B5-B7: regenerate every table of results/revision1b/{b5_representation,
# b6_thermal,b6_captures,b7_hardware,b7_knock_seeds} and compare with the shipped tables (src/audit/compare_tables.py, 1e-9).
# Default (~3 min): from the shipped fits - B5 session probabilities, the ambient-subtracted thermal fits, the knock-CNN seed fits.
#   REV1B_REFIT=1   also refits B5(a) (same learner, ten partitions; ~10 min on 9 workers) and the ambient-subtracted thermal candidates
#                   (B6a; ~8 min on 6 workers) and compares them with the shipped session probabilities / fits
#   R5_EMB=<dir>    also refits the B5(b) round-5 probes from the frozen embeddings (shipped since v2.6.1 in intermediate_r5emb/; md5 checked; ~7 min)
#   DURIAN_DATA_ROOT=<zips>  also re-reads the thermal archive for the deposit facts (B6a; ~3 min)
# The 600 knock-CNN seed fits (B7b) were made on the GPU host (src/revision1b/knock_seeds/host_seeds.sh) and are not rerun here.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONWARNINGS=ignore DURIAN_INTERMEDIATE=intermediate_common
S=results/revision1b; O=${REV1B_REPRO:-results_repro/revision1b}; D=src/revision1b; CMP="python src/audit/compare_tables.py"
rm -rf "$O/b5_representation" "$O/b6_thermal" "$O/b6_captures" "$O/b7_hardware" "$O/b7_knock_seeds"
mkdir -p "$O/b5_representation" "$O/b6_thermal/ambient" "$O/b6_captures" "$O/b7_hardware" "$O/b7_knock_seeds"
echo "[REV1B B5] representation-matched comparison"
if [ "${REV1B_REFIT:-0}" = "1" ]; then
  python $D/b5_representation/fit_matched.py "$O/b5_representation" 9 > /dev/null
  $CMP $S/b5_representation "$O/b5_representation" session_oof.parquet inner_choices.csv
else cp $S/b5_representation/session_oof.parquet $S/b5_representation/inner_choices.csv "$O/b5_representation/"; fi
if [ -n "${R5_EMB:-}" ]; then
  python $D/b5_representation/fit_probes.py "$O/b5_representation" 5 > /dev/null
  $CMP $S/b5_representation "$O/b5_representation" probe_session_oof.parquet probe_inner_choices.csv
else cp $S/b5_representation/probe_session_oof.parquet $S/b5_representation/probe_inner_choices.csv "$O/b5_representation/"; fi
python $D/b5_representation/summarize_b5.py "$O/b5_representation" > /dev/null
$CMP $S/b5_representation "$O/b5_representation" b5_summary.csv b5_ranking.csv b5_contrasts.csv
echo "[REV1B B6a] thermal deposit facts and ambient-subtracted refit"
if [ -n "${DURIAN_DATA_ROOT:-}" ]; then
  python $D/b6_thermal/thermal_facts.py "$O/b6_thermal" > /dev/null
  $CMP $S/b6_thermal "$O/b6_thermal" thermal_files.csv thermal_facts.csv
fi
if [ "${REV1B_REFIT:-0}" != "1" ]; then cp -R $S/b6_thermal/ambient/fits $S/b6_thermal/ambient/ambient_only "$O/b6_thermal/ambient/"; fi
python $D/b6_thermal/ambient_refit.py "$O/b6_thermal/ambient" 6 > /dev/null
if [ "${REV1B_REFIT:-0}" = "1" ]; then
  python - "$S/b6_thermal/ambient" "$O/b6_thermal/ambient" <<'PY'
import sys, glob, os, numpy as np
s, o = sys.argv[1:3]; n = 0; mx = 0.0
for f in sorted(glob.glob(f"{s}/**/*.npz", recursive=True)):
    a = np.load(f, allow_pickle=True); b = np.load(os.path.join(o, os.path.relpath(f, s)), allow_pickle=True); assert (a["files"] == b["files"]).all()
    for k in a.files:
        if k != "files": mx = max(mx, float(np.nanmax(np.abs(a[k] - b[k])))); n += 1
print(f"ambient-subtracted thermal refits: {n} arrays, max |diff| vs shipped = {mx}"); assert mx <= 1e-9
PY
fi
$CMP $S/b6_thermal/ambient "$O/b6_thermal/ambient" session_oof.parquet nested_choices.csv
python $D/b6_thermal/summarize_b6a.py "$O/b6_thermal" > /dev/null
$CMP $S/b6_thermal "$O/b6_thermal" thermal_ambient_summary.csv thermal_ambient_contrasts.csv ambient_proxy_by_label.csv
echo "[REV1B B6b] capture count (registered manifest)"
python $D/b6_captures/capture_count.py "$O/b6_captures" > /dev/null
python $D/b6_captures/summarize_b6b.py "$O/b6_captures" > /dev/null
$CMP $S/b6_captures "$O/b6_captures" "*.csv" fold_scores.parquet
echo "[REV1B B7a] all-GPU manifest beside the registered manifest"
DURIAN_P0_PLATFORM=gpu python $D/b6_captures/capture_count.py "$O/b7_hardware/capture_count_all_gpu" > /dev/null
python $D/b6_captures/summarize_b6b.py "$O/b7_hardware/capture_count_all_gpu" > /dev/null
$CMP $S/b7_hardware/capture_count_all_gpu "$O/b7_hardware/capture_count_all_gpu" "*.csv" fold_scores.parquet
REV1B_DIR="$O" python $D/b7_hardware/all_gpu_manifest.py "$O/b7_hardware" > /dev/null
$CMP $S/b7_hardware "$O/b7_hardware" all_gpu_values.csv all_gpu_intervals.csv
echo "[REV1B B7b] knock-CNN seed variability (shipped GPU-host seed fits)"
python $D/b7_hardware/seed_eval.py "$O/b7_knock_seeds" 5 > /dev/null
$CMP $S/b7_knock_seeds "$O/b7_knock_seeds" seed_session_oof.parquet seed_estimates.csv seed_contrasts.csv seed_variability.csv
cp $S/b7_knock_seeds/seed42_check.csv "$O/b7_knock_seeds/"
[ -f "$O/b6_thermal/thermal_facts.csv" ] || cp $S/b6_thermal/thermal_facts.csv "$O/b6_thermal/"
python $D/write_summary_b5_b7.py "$O" > /dev/null
diff -q $S/SUMMARY_pipeline.md "$O/SUMMARY_pipeline.md"
echo "REV1B B5-B7: regenerated tables and SUMMARY_pipeline.md identical to the shipped ones"
