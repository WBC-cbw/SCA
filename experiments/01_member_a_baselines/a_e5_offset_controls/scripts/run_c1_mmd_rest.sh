#!/bin/bash
set -u
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu
PY=/data/ai4sci4/uda_sca_2026/venv2/bin/python
for seed in 42 43 44; do
  echo "[start] device08 s$seed $(date -Is)" | tee -a logs/c1_mmd.log
  $PY scripts/05_train_mmd.py --method cdpa_mmd --target device08 --seed $seed >> logs/c1_mmd.log 2>&1
  rc=$?
  echo "[rc=$rc] device08 s$seed $(date -Is)" | tee -a logs/c1_mmd.log
done
touch logs/C1_MMD_DONE.txt
