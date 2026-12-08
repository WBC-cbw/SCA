#!/usr/bin/env bash
set -u
export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu
export CUDA_VISIBLE_DEVICES=1
cd /data/ai4sci4/uda_sca_2026/repo
LOG=experiments/01_member_a_baselines/a_e5_offset_controls/logs/c1_mmd.log
: > "$LOG"
while pgrep -f "04_new_device_controls.py" >/dev/null; do sleep 10; done
for t in device05 device06 device07 device08; do
  for s in 42 43 44; do
    echo "[start] $t s$s $(date -Is)" >> "$LOG"
    /data/ai4sci4/uda_sca_2026/venv2/bin/python experiments/01_member_a_baselines/a_e5_offset_controls/scripts/05_train_mmd.py --method cdpa_mmd --target "$t" --seed "$s" >> "$LOG" 2>&1
    echo "[rc=$?] $t s$s $(date -Is)" >> "$LOG"
  done
done
touch experiments/01_member_a_baselines/a_e5_offset_controls/logs/C1_MMD_DONE.txt
echo "[done] $(date -Is)" >> "$LOG"
