#!/bin/bash
set -u
cd /data/ai4sci4/uda_sca_2026/work
export MPLCONFIGDIR=/tmp/mpl_center
PY=/data/ai4sci4/uda_sca_2026/venv2/bin/python
LOG=/data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/logs
EVAL=/data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/scripts/evaluate_center.py
rm -f "$LOG/CENTER_SRV_EVAL_DONE.txt"
while [ ! -f "$LOG/CENTER_SRV_DONE.txt" ]; do sleep 30; done
echo "[$(date '+%F %T')] training done, start eval" >> "$LOG/center_srv_eval.log"
"$PY" "$EVAL" --seeds 42,43,44 >> "$LOG/center_srv_eval.log" 2>&1
echo "[$(date '+%F %T')] eval exit=$?" >> "$LOG/center_srv_eval.log"
echo DONE > "$LOG/CENTER_SRV_EVAL_DONE.txt"
