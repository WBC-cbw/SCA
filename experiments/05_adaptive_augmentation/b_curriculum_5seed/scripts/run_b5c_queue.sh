#!/bin/bash
set -u
export LC_ALL=C
export CUDA_VISIBLE_DEVICES=0
export TMPDIR=/data/ai4sci4/uda_sca_2026/tmp
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/data/ai4sci4/uda_sca_2026/tmp/mpl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu
B=/data/ai4sci4/uda_sca_2026
cd "$B/work" || exit 1
PY=$B/venv2/bin/python
A3=$B/repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/scripts
LOGS=$B/logs
mkdir -p "$B/work/runs/a9_curriculum" "$B/models/a9_curriculum"
LOG=$LOGS/b5c_queue.log
echo "[b5c] queue start $(date '+%F %T')" | tee -a "$LOG"

run_cdpa () {
  local sh=$1; local s=$2; local tg=$3; local oroot=$4; local mroot=$5; shift 5
  local name="cdpa_${sh}_s${s}_${tg}"
  echo "[b5c] start $name $(date '+%F %T')" | tee -a "$LOG"
  "$PY" "$A3/train_cdpa.py" --shift "$sh" --seed "$s" --tag "$tg" \
      --out-root "$oroot" --models-root "$mroot" "$@" >> "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "[b5c] done  $name rc=$rc $(date '+%F %T')" | tee -a "$LOG"
}

for sh in desync50 desync100; do
  for s in 45 46; do
    run_cdpa "$sh" "$s" "aug250cur" "$B/work/runs/a9_curriculum" "$B/models/a9_curriculum" \
        --shift-aug-max 250 --shift-aug-warmup 15 --shift-aug-curriculum --shift-aug-curriculum-epochs 20 \
        --shift-aug-frac 1.0 --shift-aug-mode zero
  done
done
echo "[b5c] queue end $(date '+%F %T')" | tee -a "$LOG"
touch "$LOGS/B5C_QUEUE_DONE.txt"
