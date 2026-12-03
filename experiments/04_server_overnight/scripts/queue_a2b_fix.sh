#!/bin/bash
set -u
export LC_ALL=C
export CUDA_VISIBLE_DEVICES=0
export TMPDIR=/data/ai4sci4/uda_sca_2026/tmp
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/data/ai4sci4/uda_sca_2026/tmp/mpl
B=/data/ai4sci4/uda_sca_2026
cd "$B/work" || exit 1
PY=$B/venv2/bin/python
A2=$B/repo/experiments/01_member_a_baselines/a_e2_uda_baselines/scripts
LOGS=$B/logs
for i in $(seq 1 240); do [ -f "$LOGS/QUEUE_A4_DONE.txt" ] && break; sleep 60; done
echo "[a2bfix] a4 done or timeout $(date '+%F %T')" | tee -a "$LOGS/queue_a2b_fix.log"
run_one () {
  local variant="$1" seed="$2" tag="$3"
  echo "[a2bfix] start $tag $(date '+%F %T')" | tee -a "$LOGS/queue_a2b_fix.log"
  "$PY" "$A2/train_uda_ab.py" --variant "$variant" --shift desync50 --seed "$seed" \
     --out-root "$B/work/runs/a2b_v2" --models-root "$B/models/a2b_v2" --tag v2 \
     > "$LOGS/a2b_v2_$tag.log" 2>&1
  echo "[a2bfix] done  $tag rc=$? $(date '+%F %T')" | tee -a "$LOGS/queue_a2b_fix.log"
}
run_one ""  42 base
for s in 42 43 44; do run_one "A" "$s" "A_s$s"; done
for s in 42 43 44; do run_one "C" "$s" "C_s$s"; done
echo "[a2bfix] ALL DONE $(date '+%F %T')" | tee -a "$LOGS/queue_a2b_fix.log"
touch "$LOGS/QUEUE_A2B_FIX_DONE.txt"
