#!/bin/bash
set -u
export LC_ALL=C
export CUDA_VISIBLE_DEVICES=1   # GPU0 is busy (12.9GB by others); GPU1 has ~20GB free
export TMPDIR=/data/ai4sci4/uda_sca_2026/tmp
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/data/ai4sci4/uda_sca_2026/tmp/mpl
B=/data/ai4sci4/uda_sca_2026
cd "$B/work" || exit 1
PY=$B/venv2/bin/python
A3=$B/repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/scripts
LOGS=$B/logs
RUNS=$B/work/runs/a5_aug
MODELS=$B/models/a5_aug
mkdir -p "$RUNS" "$MODELS"
echo "[aug] start $(date '+%F %T')" | tee -a "$LOGS/queue_aug.log"
for sh in desync50 desync100; do
  for s in 42 43 44; do
    tag="cdpa_${sh}_s${s}_aug100w15"
    echo "[aug] start $tag $(date '+%F %T')" | tee -a "$LOGS/queue_aug.log"
    "$PY" "$A3/train_cdpa.py" --shift "$sh" --seed "$s" \
      --shift-aug-max 100 --shift-aug-warmup 15 --shift-aug-frac 1.0 --shift-aug-mode zero \
      --out-root "$RUNS" --models-root "$MODELS" --tag aug100w15 >> "$LOGS/$tag.log" 2>&1
    echo "[aug] done  $tag rc=$? $(date '+%F %T')" | tee -a "$LOGS/queue_aug.log"
  done
done
echo "[aug] ALL DONE $(date '+%F %T')" | tee -a "$LOGS/queue_aug.log"
touch "$LOGS/QUEUE_AUG_DONE.txt"
