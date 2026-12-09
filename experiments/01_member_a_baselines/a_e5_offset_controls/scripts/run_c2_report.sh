#!/bin/bash
set -u
A5=/data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/a_e5_offset_controls
cd "$A5/scripts"
export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu
export CUDA_VISIBLE_DEVICES=1
export MPLCONFIGDIR="$A5/.mplconfig"
PY=/data/ai4sci4/uda_sca_2026/venv2/bin/python
LOG="$A5/logs/c2_report.log"
: > "$LOG"
echo "WAIT_C2 $(date -Is)" >> "$LOG"
while [ ! -f "$A5/results/c2_reverse/C2_ALL_DONE.txt" ]; do
  if [ -f "$A5/results/c2_reverse/C2_ALL_FAILED.txt" ]; then
    echo "C2_FAILED $(date -Is)" >> "$LOG"
    exit 2
  fi
  sleep 10
done
echo "C2_DONE $(date -Is)" >> "$LOG"
"$PY" 26_report_c2.py >> "$LOG" 2>&1
rc=$?; echo "END_REPORT rc=$rc $(date -Is)" >> "$LOG"
if [ "$rc" -ne 0 ]; then echo "report failed" > "$A5/results/c2_reverse/C2_REPORT_FAILED.txt"; exit "$rc"; fi
echo "REPORT_DONE $(date -Is)" > "$A5/results/c2_reverse/C2_REPORT_DONE.txt"
echo "DONE $(date -Is)" >> "$LOG"
