#!/bin/bash
set -u
A5=/data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/a_e5_offset_controls
cd "$A5/scripts"
export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu
export CUDA_VISIBLE_DEVICES=1
PY=/data/ai4sci4/uda_sca_2026/venv2/bin/python
mkdir -p "$A5/logs" "$A5/results/c2_reverse"
LOG="$A5/logs/c2_source_queue.log"
: > "$LOG"
echo "START $(date -Is)" >> "$LOG"
for src in device02 device04; do
  for seed in 42 43 44; do
    echo "RUN $src s$seed $(date -Is)" >> "$LOG"
    "$PY" 21_train_c2_source.py --sources "$src" --seeds "$seed" --skip-existing >> "$LOG" 2>&1
    rc=$?
    echo "END $src s$seed rc=$rc $(date -Is)" >> "$LOG"
    if [ "$rc" -ne 0 ]; then
      echo "FAILED $src s$seed rc=$rc" > "$A5/results/c2_reverse/C2_SOURCE_FAILED.txt"
      exit "$rc"
    fi
  done
done
echo "DONE $(date -Is)" > "$A5/results/c2_reverse/C2_SOURCE_DONE.txt"
echo "DONE $(date -Is)" >> "$LOG"
