#!/bin/bash
# Center-CMMD 补 seed：d50 s43/s44（GPU0）与 d100 s43/s44（GPU1）并行。
# 与本地 s42 完全同参（75 ep / RMSprop 1e-5 / bs200 / raw int8 / oracle 类标签）。
set -u
cd /data/ai4sci4/uda_sca_2026/work
export MPLCONFIGDIR=/tmp/mpl_center
PY=/data/ai4sci4/uda_sca_2026/venv2/bin/python
S=/data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/scripts/train_cdpa_center.py
OUT=/data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/results_center
MOD=/data/ai4sci4/uda_sca_2026/repo/outputs/models/a_e3_center
LOG=/data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/logs
mkdir -p "$OUT" "$MOD" "$LOG"

one() {  # gpu shift seed
  local gpu=$1 shift=$2 seed=$3
  local name="cdpa_center_${shift}_s${seed}"
  local t0=$(date +%s)
  echo "[$(date '+%F %T')] start $name on GPU$gpu" >> "$LOG/center_srv_queue.log"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" "$S" --shift "$shift" --seed "$seed" \
      --center --oracle-class-labels --out-root "$OUT" --models-root "$MOD" \
      >> "$LOG/center_srv_${shift}_s${seed}.log" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] done $name exit=$rc in $(( $(date +%s) - t0 ))s" >> "$LOG/center_srv_queue.log"
}

( one 0 desync50 43; one 0 desync50 44 ) &
P0=$!
( one 1 desync100 43; one 1 desync100 44 ) &
P1=$!
wait $P0 $P1
echo "ALL_DONE $(date '+%F %T')" > "$LOG/CENTER_SRV_DONE.txt"
echo "[$(date '+%F %T')] ALL_DONE" >> "$LOG/center_srv_queue.log"
