#!/usr/bin/env bash
# Revision 1, RA3 (label policy): regenerate every table of results/revision1/label_policy/ and compare with the shipped tables.
# Default: evaluation from the shipped predictions (classical fits, GPU knock-CNN recording probabilities, F3 session probabilities); under 1 min.
#   LP_REFIT=1  also refits the thermal SVM-RBF and the RGB probe (10 partitions x 4 training sets + 60 control draws; ~30 min on
#               4 cores) and compares them with the shipped fits (max |diff| must be 0 on the platform of the shipped fits).
# The knock-CNN refits (692 GPU fits + 60 seed-diagnostic fits: cnn_label.py + cnn_pack.py) and the F3 refits (f3_label.py, frozen round-5 embeddings) are
# not rerun here; see results/revision1/label_policy/RESULTS_SUMMARY.md, "What was run and where".
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONWARNINGS=ignore DURIAN_INTERMEDIATE=intermediate_common
S=results/revision1/label_policy; O=${LP_REPRO:-results_repro/revision1/label_policy}; D=src/revision1/label_policy
rm -rf "$O"; mkdir -p "$O"
LP_OUT=$O python $D/prepare_lists.py "$O/cnn_kit" > /dev/null
python src/audit/compare_tables.py $S "$O" control_sessions.csv cnn_lists_summary.csv
cp $S/cnn_recording_probs.parquet $S/cnn_seed_recording_probs.parquet $S/f3_sessions.parquet $S/f3_ctrl_sessions.parquet "$O"/
if [ "${LP_REFIT:-0}" = "1" ]; then
  LP_OUT=$O python $D/classical_fits.py partitions p0 p1 p2 p3 p4 p5 p6 p7 p8 p9 > "$O/classical_partitions.log"
  LP_OUT=$O python $D/classical_fits.py controls > "$O/classical_controls.log"
  python - "$S" "$O" <<'PY'
import sys, glob, os, numpy as np
s, o = sys.argv[1:3]; n = 0; mx = 0.0
for f in sorted(glob.glob(f"{s}/fits*/**/*.npz", recursive=True)):
    a = np.load(f, allow_pickle=True); b = np.load(os.path.join(o, os.path.relpath(f, s)), allow_pickle=True)
    assert (a["files"] == b["files"]).all(); mx = max(mx, float(np.nanmax(np.abs(a["outer"] - b["outer"])))); n += 1
print(f"classical refits: {n} files, max |diff| vs shipped = {mx}"); assert n == 200 and mx <= 1e-9
PY
else
  cp -R $S/fits $S/fits_ctrl "$O"/
fi
LP_OUT=$O python $D/evaluate_lp.py partitions > /dev/null
LP_OUT=$O python $D/evaluate_lp.py controls > /dev/null
LP_OUT=$O python $D/evaluate_lp.py lobo > /dev/null
LP_OUT=$O python $D/evaluate_lp.py lobo_controls > /dev/null
LP_OUT=$O python $D/evaluate_lp.py lobo_seeds > /dev/null
python src/audit/compare_tables.py $S "$O" partition_cells.csv partition_fusion_minus_sound.csv across_partitions.csv retraining_effect.csv control_draws.csv control_summary.csv \
       control_shipped_three_draws.csv lobo_scores.csv lobo_contrasts.csv lobo_population.csv lobo_r6_shifts.csv \
       lobo_control_draws.csv lobo_control_summary.csv lobo_seed_scores.csv lobo_seed_contrasts.csv lobo_seed_summary.csv lobo_seed_fall.csv lobo_seed_agreement.csv
echo "RA3 label policy: regenerated tables identical to the shipped ones"
