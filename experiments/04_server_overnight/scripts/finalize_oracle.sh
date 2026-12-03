#!/bin/bash
set -u
export LC_ALL=C
export TMPDIR=/data/ai4sci4/uda_sca_2026/tmp
export MPLCONFIGDIR=/data/ai4sci4/uda_sca_2026/tmp/mpl
export PYTHONUNBUFFERED=1
B=/data/ai4sci4/uda_sca_2026
PY=$B/venv2/bin/python
LOGS=$B/logs
RUNS=$B/work/runs/a4_oracle
for i in $(seq 1 420); do [ -f "$LOGS/QUEUE_ORACLE_DONE.txt" ] && break; sleep 60; done
echo "[finalize-oracle] queue done or timeout $(date '+%F %T')" >> "$LOGS/finalize_oracle.log"
"$PY" "$B/repo/experiments/04_server_overnight/scripts/summarize_overnight.py" \
  --results "$RUNS" --out "$RUNS/summary_overnight.json" >> "$LOGS/finalize_oracle.log" 2>&1
echo "[finalize-oracle] summarize rc=$? $(date '+%F %T')" >> "$LOGS/finalize_oracle.log"
touch "$LOGS/ORACLE_SUMMARY_DONE.txt"
