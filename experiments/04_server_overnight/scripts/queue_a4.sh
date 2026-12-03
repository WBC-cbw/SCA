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
RUNS=$B/work/runs/a4
echo "[a4queue] start $(date '+%F %T')" | tee -a "$LOGS/queue_a4.log"
for sh in desync50 desync100; do
  for s in 42 43 44; do
    tag="a4_cw_${sh}_s$s"
    echo "[a4queue] start $tag $(date '+%F %T')" | tee -a "$LOGS/queue_a4.log"
    "$PY" "$A3/train_cdpa_cw.py" --shift "$sh" --seed "$s" --out-root "$RUNS" --models-root "$B/models/a4" >> "$LOGS/$tag.log" 2>&1
    echo "[a4queue] done  $tag rc=$? $(date '+%F %T')" | tee -a "$LOGS/queue_a4.log"
  done
done
echo "[a4queue] ALL DONE $(date '+%F %T')" | tee -a "$LOGS/queue_a4.log"
touch "$LOGS/QUEUE_A4_DONE.txt"
