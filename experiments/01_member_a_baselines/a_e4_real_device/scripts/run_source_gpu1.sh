#!/bin/bash
cd /data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/a_e4_real_device
export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1
PY=/data/ai4sci4/uda_sca_2026/venv2/bin/python
mkdir -p logs results/source results/runs
echo "[$(date +%H:%M:%S)] start source s43" >> logs/source_queue.log
CUDA_VISIBLE_DEVICES=1 $PY scripts/train_source.py --seed 43 >> logs/source_s43.log 2>&1
echo "[$(date +%H:%M:%S)] source s43 rc=$?" >> logs/source_queue.log
CUDA_VISIBLE_DEVICES=1 $PY scripts/source_predict.py --seed 43 >> logs/source_predict_s43.log 2>&1
echo "[$(date +%H:%M:%S)] predict s43 rc=$?" >> logs/source_queue.log
echo done > logs/SOURCE_GPU1_DONE.txt
