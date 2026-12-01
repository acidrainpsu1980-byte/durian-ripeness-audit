#!/usr/bin/env bash
# Revision 1b, B7b: knock-CNN seed variability on all ten fruit partitions, GPU host (RTX 3090 Ti, env flyvis-cuda: the env of the
# shipped intermediate_v14/cnn fits). Run in a directory holding cnn_part_seed.py, jobs.txt and the inputs of cnn_part.py
# (mels.npy, features_sound_knocks.parquet, rec2_meta.parquet, partitions.csv, file_label_common.csv, exclude_recordings.txt) and,
# for the seed-42 check, ref/ = the shipped intermediate_v14/cnn fits.
# 1) seed-42 check: 6 fits with the default seed compared byte for byte with the shipped fits; 2) seeds 1-4, 150 fits each, one lane per seed.
set -eo pipefail
PY=${PY:-~/miniconda3/envs/flyvis-cuda/bin/python}
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version(), torch.cuda.get_device_name(0))" | tee env.txt
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >> env.txt
CHK="p0:outer:0 p0:pair:12 p3:outer:2 p5:pair:04 p9:outer:4 p9:pair:34"
$PY cnn_part_seed.py out/seed42chk $CHK > seed42chk.log 2>&1
echo "job,md5_new,md5_shipped,identical" > seed42_check.csv
for j in $CHK; do f=cnn_$(echo $j | tr ':' '_').npy; a=$(md5sum out/seed42chk/$f | cut -d' ' -f1); b=$(md5sum ref/$f | cut -d' ' -f1)
  echo "$j,$a,$b,$([ "$a" = "$b" ] && echo 1 || echo 0)" >> seed42_check.csv; done
cat seed42_check.csv
pids=()
for s in 1 2 3 4; do CNN_SEED=$s $PY cnn_part_seed.py out/seed$s $(cat jobs.txt | xargs) > seed$s.log 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait $p; done
tail -n 2 seed*.log
for s in 1 2 3 4; do n=$(ls out/seed$s | wc -l); echo "seed $s fits $n"; done
tar czf knock_seed_fits.tgz -C out seed1 seed2 seed3 seed4 seed42chk
ls -lh knock_seed_fits.tgz
