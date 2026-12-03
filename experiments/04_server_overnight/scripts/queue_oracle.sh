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
A3=$B/repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/scripts
LOGS=$B/logs
RUNS=$B/work/runs/a4_oracle
MODELS=$B/models/a4_oracle
mkdir -p "$RUNS" "$MODELS"
echo "[oracle] start $(date '+%F %T')" | tee -a "$LOGS/queue_oracle.log"
for sh in desync50 desync100; do
  for s in 42 43 44; do
    tag="cdpa_cw_${sh}_s${s}_oracle"
    echo "[oracle] start $tag $(date '+%F %T')" | tee -a "$LOGS/queue_oracle.log"
    "$PY" "$A3/train_cdpa_cw.py" --shift "$sh" --seed "$s" --oracle-class-labels \
      --out-root "$RUNS" --models-root "$MODELS" --tag oracle >> "$LOGS/$tag.log" 2>&1
    echo "[oracle] done  $tag rc=$? $(date '+%F %T')" | tee -a "$LOGS/queue_oracle.log"
  done
done
echo "[oracle] ALL DONE $(date '+%F %T')" | tee -a "$LOGS/queue_oracle.log"
touch "$LOGS/QUEUE_ORACLE_DONE.txt"
