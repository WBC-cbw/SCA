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
mkdir -p "$B/work/runs/c_sweep" "$B/models/c_sweep"
LOG=$LOGS/c_sweep_${SHIFT}_gpu${GPU}.log
echo "[c_sweep] start $SHIFT gpu$GPU $(date '+%F %T')" | tee -a "$LOG"
for s in 43 44; do
  for S in 50 150 250; do
    tg="aug${S}w15"
    name="cdpa_${SHIFT}_s${s}_${tg}"
    if [ -f "$B/work/runs/c_sweep/$name/predictions_attack.npy" ] && [ -f "$B/work/runs/c_sweep/$name/run_meta.json" ]; then
      echo "[c_sweep] skip $name (exists)" | tee -a "$LOG"
      continue
    fi
    echo "[c_sweep] start $name $(date '+%F %T')" | tee -a "$LOG"
    "$PY" "$A3/train_cdpa.py" --shift "$SHIFT" --seed "$s" --tag "$tg" \
        --out-root "$B/work/runs/c_sweep" --models-root "$B/models/c_sweep" \
        --shift-aug-max "$S" --shift-aug-warmup 15 --shift-aug-frac 1.0 --shift-aug-mode zero \
        >> "$LOGS/${name}.log" 2>&1
    echo "[c_sweep] done  $name rc=$? $(date '+%F %T')" | tee -a "$LOG"
  done
done
echo "[c_sweep] end $SHIFT gpu$GPU $(date '+%F %T')" | tee -a "$LOG"
touch "$LOGS/C_SWEEP_${SHIFT}_DONE.txt"
