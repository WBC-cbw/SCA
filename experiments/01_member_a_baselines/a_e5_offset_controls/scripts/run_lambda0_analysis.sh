#!/bin/bash
set -u
A5=/data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/a_e5_offset_controls
cd "$A5/scripts"
export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu
export CUDA_VISIBLE_DEVICES=1
export MPLCONFIGDIR="$A5/.mplconfig"
PY=/data/ai4sci4/uda_sca_2026/venv2/bin/python
LOG="$A5/logs/lambda0_analysis.log"
: > "$LOG"
echo "WAIT_LAMBDA0 $(date -Is)" >> "$LOG"
while [ ! -f "$A5/results/lambda0/LAMBDA0_DONE.txt" ]; do
  if [ -f "$A5/results/lambda0/LAMBDA0_FAILED.txt" ]; then
    echo "LAMBDA0_FAILED $(date -Is)" >> "$LOG"
    exit 2
  fi
  sleep 20
done
echo "LAMBDA0_DONE $(date -Is)" >> "$LOG"
"$PY" 30_eval_lambda0.py >> "$LOG" 2>&1
rc=$?; echo "END_EVAL rc=$rc $(date -Is)" >> "$LOG"
if [ "$rc" -ne 0 ]; then echo "eval failed" > "$A5/results/lambda0/LAMBDA0_ANALYSIS_FAILED.txt"; exit "$rc"; fi
"$PY" 31_plot_lambda0.py >> "$LOG" 2>&1
rc=$?; echo "END_PLOT rc=$rc $(date -Is)" >> "$LOG"
if [ "$rc" -ne 0 ]; then echo "plot failed" > "$A5/results/lambda0/LAMBDA0_ANALYSIS_FAILED.txt"; exit "$rc"; fi
"$PY" 32_report_lambda0.py >> "$LOG" 2>&1
rc=$?; echo "END_REPORT rc=$rc $(date -Is)" >> "$LOG"
if [ "$rc" -ne 0 ]; then echo "report failed" > "$A5/results/lambda0/LAMBDA0_ANALYSIS_FAILED.txt"; exit "$rc"; fi
echo "ANALYSIS_DONE $(date -Is)" > "$A5/results/lambda0/LAMBDA0_ANALYSIS_DONE.txt"
echo "DONE $(date -Is)" >> "$LOG"
