#!/bin/bash
set -u
export LC_ALL=C
export TMPDIR=/data/ai4sci4/uda_sca_2026/tmp
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/data/ai4sci4/uda_sca_2026/tmp/mpl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu
SHIFT=$1
GPU=$2
export CUDA_VISIBLE_DEVICES=$GPU
B=/data/ai4sci4/uda_sca_2026
cd "$B/work" || exit 1
PY=$B/venv2/bin/python
A3=$B/repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/scripts
LOGS=$B/logs
mkdir -p "$B/work/runs/aug_nommd" "$B/models/aug_nommd" "$LOGS"
LOG=$LOGS/aug_nommd_${SHIFT}_gpu${GPU}.log
echo "[aug_nommd] start ${SHIFT} gpu${GPU} $(date '+%F %T')" | tee -a "$LOG"
for s in 42 43 44; do
  tg="aug100w15_nommd"
  name="cdpa_${SHIFT}_s$(printf %s "$s")_$(printf %s "$tg")"
  if [ -f "$B/work/runs/aug_nommd/$name/predictions_attack.npy" ] && [ -f "$B/work/runs/aug_nommd/$name/run_meta.json" ]; then
    echo "[aug_nommd] skip $name (exists)" | tee -a "$LOG"; continue
  fi
  echo "[aug_nommd] start $name $(date '+%F %T')" | tee -a "$LOG"
  "$PY" "$A3/train_cdpa.py" --shift "$SHIFT" --seed "$s" --tag "$tg" --lambda-mmd 0.0 \
      --shift-aug-max 100 --shift-aug-warmup 15 --shift-aug-frac 1.0 --shift-aug-mode zero \
      --out-root "$B/work/runs/aug_nommd" --models-root "$B/models/aug_nommd" \
      >> "$LOGS/$(printf %s "$name").log" 2>&1
  rc=$?
  echo "[aug_nommd] done  $name rc=$rc $(date '+%F %T')" | tee -a "$LOG"
  echo "$name $rc" >> "$LOGS/aug_nommd_${SHIFT}_rc.txt"
done
echo "[aug_nommd] end ${SHIFT} gpu${GPU} $(date '+%F %T')" | tee -a "$LOG"
touch "$LOGS/AUG_NOMMD_${SHIFT}_DONE.txt"
