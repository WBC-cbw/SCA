#!/bin/bash
set -u
A5=/data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/a_e5_offset_controls
cd "$A5/scripts"
export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu
export CUDA_VISIBLE_DEVICES=1
export MPLCONFIGDIR="$A5/.mplconfig"
PY=/data/ai4sci4/uda_sca_2026/venv2/bin/python
LOG="$A5/logs/c2_all_queue.log"
: > "$LOG"
echo "WAIT_SOURCES $(date -Is)" >> "$LOG"
while [ ! -f "$A5/results/c2_reverse/C2_SOURCE_DONE.txt" ]; do
  if [ -f "$A5/results/c2_reverse/C2_SOURCE_FAILED.txt" ]; then
    echo "SOURCE_FAILED $(date -Is)" >> "$LOG"
    echo "source failed" > "$A5/results/c2_reverse/C2_ALL_FAILED.txt"
    exit 2
  fi
  sleep 20
done
echo "SOURCES_DONE $(date -Is)" >> "$LOG"
for src in device02 device04; do
  for seed in 42 43 44; do
    echo "RUN_MMD $src s$seed $(date -Is)" >> "$LOG"
    "$PY" 22_train_c2_mmd.py --source-device "$src" --seed "$seed" --skip-existing >> "$LOG" 2>&1
    rc=$?
    echo "END_MMD $src s$seed rc=$rc $(date -Is)" >> "$LOG"
    if [ "$rc" -ne 0 ]; then
      echo "mmd failed $src s$seed rc=$rc" > "$A5/results/c2_reverse/C2_ALL_FAILED.txt"
      exit "$rc"
    fi
  done
done
echo "RUN_CONTROLS $(date -Is)" >> "$LOG"
"$PY" 23_c2_controls.py --sources device02,device04 --seeds 42,43,44 --draws 20 >> "$LOG" 2>&1
rc=$?
echo "END_CONTROLS rc=$rc $(date -Is)" >> "$LOG"
if [ "$rc" -ne 0 ]; then echo "controls failed rc=$rc" > "$A5/results/c2_reverse/C2_ALL_FAILED.txt"; exit "$rc"; fi
"$PY" 24_summarize_c2.py >> "$LOG" 2>&1
rc=$?
echo "END_SUMMARY rc=$rc $(date -Is)" >> "$LOG"
if [ "$rc" -ne 0 ]; then echo "summary failed rc=$rc" > "$A5/results/c2_reverse/C2_ALL_FAILED.txt"; exit "$rc"; fi
"$PY" 25_plot_c2.py >> "$LOG" 2>&1
rc=$?
echo "END_PLOT rc=$rc $(date -Is)" >> "$LOG"
if [ "$rc" -ne 0 ]; then echo "plot failed rc=$rc" > "$A5/results/c2_reverse/C2_ALL_FAILED.txt"; exit "$rc"; fi
echo "DONE $(date -Is)" > "$A5/results/c2_reverse/C2_ALL_DONE.txt"
echo "DONE $(date -Is)" >> "$LOG"
