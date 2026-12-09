#!/bin/bash
set -u
A5=/data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/a_e5_offset_controls
cd "$A5/scripts"
export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu
export CUDA_VISIBLE_DEVICES=1
PY=/data/ai4sci4/uda_sca_2026/venv2/bin/python
LOG="$A5/logs/lambda0_queue.log"
mkdir -p "$A5/results/lambda0"
: > "$LOG"
echo "WAIT_C2 $(date -Is)" >> "$LOG"
while [ ! -f "$A5/results/c2_reverse/C2_ALL_DONE.txt" ] && [ ! -f "$A5/results/c2_reverse/C2_ALL_FAILED.txt" ]; do
  sleep 20
done
if [ -f "$A5/results/c2_reverse/C2_ALL_FAILED.txt" ]; then
  echo "C2_FAILED_BUT_CONTINUE_LAMBDA0 $(date -Is)" >> "$LOG"
else
  echo "C2_DONE $(date -Is)" >> "$LOG"
fi
for target in device06 device07; do
  for seed in 42 43 44; do
    run="cdpa_mmd_${target}_s${seed}_lam0"
    if [ -f "$A5/results/runs/$run/eval.json" ]; then
      echo "SKIP $run exists $(date -Is)" >> "$LOG"
      continue
    fi
    echo "RUN $run $(date -Is)" >> "$LOG"
    "$PY" 05_train_mmd.py --method cdpa_mmd --target "$target" --seed "$seed" --lambda-mmd 0 --tag lam0 >> "$LOG" 2>&1
    rc=$?
    echo "END $run rc=$rc $(date -Is)" >> "$LOG"
    if [ "$rc" -ne 0 ]; then
      echo "lambda0 failed $run rc=$rc" > "$A5/results/lambda0/LAMBDA0_FAILED.txt"
      exit "$rc"
    fi
  done
done
echo "DONE $(date -Is)" > "$A5/results/lambda0/LAMBDA0_DONE.txt"
echo "DONE $(date -Is)" >> "$LOG"
