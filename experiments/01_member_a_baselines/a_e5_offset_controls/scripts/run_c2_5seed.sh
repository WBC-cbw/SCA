#!/usr/bin/env bash
set -u
set -o pipefail
REPO=/data/ai4sci4/uda_sca_2026/repo
A5="$REPO/experiments/01_member_a_baselines/a_e5_offset_controls"
PY=/data/ai4sci4/uda_sca_2026/venv2/bin/python
C5="$A5/results/c2_reverse_5seed"
mkdir -p "$C5/logs"
LOG="$C5/logs/c2_5seed_queue.log"
export CUDA_VISIBLE_DEVICES=1
cd "$A5" || exit 1
echo "START $(date -Is) host=$(hostname)" | tee -a "$LOG"
status=0
echo "[stage source] $(date -Is)" | tee -a "$LOG"
"$PY" scripts/34_c2_5seed_stage.py source --sources device02,device04 --seeds 45,46 --epochs 75 --lr 1e-5 --batch-size 200 --save-every 5 --skip-existing >> "$LOG" 2>&1
rc=$?; echo "[stage source rc=$rc] $(date -Is)" | tee -a "$LOG"; [ $rc -ne 0 ] && status=1
for src in device02 device04; do
  for seed in 45 46; do
    echo "[stage mmd $src s$seed] $(date -Is)" | tee -a "$LOG"
    "$PY" scripts/34_c2_5seed_stage.py mmd --source-device "$src" --target device01 --seed "$seed" --epochs 75 --lr 1e-5 --batch-size 200 --lambda-mmd 0.1 --skip-existing >> "$LOG" 2>&1
    rc=$?; echo "[stage mmd $src s$seed rc=$rc] $(date -Is)" | tee -a "$LOG"; [ $rc -ne 0 ] && status=1
  done
done
echo "[stage controls] $(date -Is)" | tee -a "$LOG"
"$PY" scripts/34_c2_5seed_stage.py controls --sources device02,device04 --seeds 45,46 --draws 20 >> "$LOG" 2>&1
rc=$?; echo "[stage controls rc=$rc] $(date -Is)" | tee -a "$LOG"; [ $rc -ne 0 ] && status=1
if [ $status -eq 0 ]; then
  printf 'OK %s\n' "$(date -Is)" > "$C5/C2_5SEED_DONE.txt"
else
  printf 'FAILED %s\n' "$(date -Is)" > "$C5/C2_5SEED_FAILED.txt"
fi
echo "END status=$status $(date -Is)" | tee -a "$LOG"
exit $status
