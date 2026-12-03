#!/bin/bash
# 服务器端夜间队列：DANN 审计 A/B/C（desync50, seed 42 对照+3 seeds）+ P-CMMD（d50/d100 x 3 seeds）
set -u
export LC_ALL=C
export CUDA_VISIBLE_DEVICES=0
export TMPDIR=/data/ai4sci4/uda_sca_2026/tmp
export PYTHONUNBUFFERED=1
B=/data/ai4sci4/uda_sca_2026
REPO=$B/repo
cd "$B/work" || exit 1
PY=$B/venv2/bin/python
A2=$REPO/experiments/01_member_a_baselines/a_e2_uda_baselines/scripts
A3=$REPO/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/scripts
RUNS=$B/work/runs
LOGS=$B/logs
mkdir -p "$RUNS" "$LOGS"
echo "[queue] start $(date '+%F %T')" | tee -a "$LOGS/queue_overnight.log"
run_one() {
  local tag="$1"; local script="$2"; shift 2
  echo "[queue] start $tag $(date '+%F %T')" | tee -a "$LOGS/queue_overnight.log"
  "$PY" "$script" "$@" >> "$LOGS/$tag.log" 2>&1
  local rc=$?
  echo "[queue] done  $tag rc=$rc $(date '+%F %T')" | tee -a "$LOGS/queue_overnight.log"
}
for s in 42; do
  run_one "a2b_base_d50_s$s" "$A2/train_uda_ab.py" --variant "" --shift desync50 --seed "$s" --out-root "$RUNS/a2b" --models-root "$B/models/a2b"
done
for v in A B C; do
  for s in 42 43 44; do
    run_one "a2b_${v}_d50_s$s" "$A2/train_uda_ab.py" --variant "$v" --shift desync50 --seed "$s" --out-root "$RUNS/a2b" --models-root "$B/models/a2b"
  done
done
for sh in desync50 desync100; do
  for s in 42 43 44; do
    run_one "a4_cw_${sh}_s$s" "$A3/train_cdpa_cw.py" --shift "$sh" --seed "$s" --out-root "$RUNS/a4" --models-root "$B/models/a4"
  done
done
echo "[queue] ALL DONE $(date '+%F %T')" | tee -a "$LOGS/queue_overnight.log"
touch "$LOGS/QUEUE_OVERNIGHT_DONE.txt"
