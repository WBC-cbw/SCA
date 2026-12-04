#!/bin/bash
# 5-seed 配对补跑：desync50（GPU0）与 desync100（GPU1）各补 s45/s46，
# 每组 = base CDPA-MMD s45 -> base s46 -> center CMMD s45 -> center s46。
# 跑完自动 eval（eval_pair_5seed.py）与汇总（build_center_nseed.py）。
set -u
cd /data/ai4sci4/uda_sca_2026/work
export MPLCONFIGDIR=/tmp/mpl_pair
# 2026-12-04 06:50 系统自动升级用户态驱动到 580.196.07，但内核模块仍是 580.178.04
# （需重启才换）。这里用同版本旧库绕过 NVML driver/library mismatch；重启后内核模块
# 变成新版本时自动退回系统库。
NVK=$(cat /sys/module/nvidia/version 2>/dev/null || echo "")
if [ "$NVK" = "580.178.04" ] && [ -d /data/ai4sci4/uda_sca_2026/nv178 ]; then
  export LD_LIBRARY_PATH="/data/ai4sci4/uda_sca_2026/nv178:${LD_LIBRARY_PATH:-}"
fi

PY=/data/ai4sci4/uda_sca_2026/venv2/bin/python
S=/data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/scripts
ROOT=/data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn
OUT_B=$ROOT/results
MOD_B=/data/ai4sci4/uda_sca_2026/repo/outputs/models/a_e3
OUT_C=$ROOT/results_center
MOD_C=/data/ai4sci4/uda_sca_2026/repo/outputs/models/a_e3_center
LOG=$ROOT/logs
mkdir -p "$OUT_B" "$OUT_C" "$MOD_B" "$MOD_C" "$LOG"

one() {  # gpu method shift seed
  local gpu=$1 method=$2 shift=$3 seed=$4
  local t0=$(date +%s) rc=0
  if [ "$method" = "base" ]; then
    echo "[$(date '+%F %T')] start base $shift s$seed on GPU$gpu" >> "$LOG/pair_srv_queue.log"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$S/train_cdpa.py" --shift "$shift" --seed "$seed" \
        --out-root "$OUT_B" --models-root "$MOD_B" \
        >> "$LOG/pair_srv_base_${shift}_s${seed}.log" 2>&1 || rc=$?
  else
    echo "[$(date '+%F %T')] start center $shift s$seed on GPU$gpu" >> "$LOG/pair_srv_queue.log"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$S/train_cdpa_center.py" --shift "$shift" --seed "$seed" \
        --center --oracle-class-labels --out-root "$OUT_C" --models-root "$MOD_C" \
        >> "$LOG/pair_srv_center_${shift}_s${seed}.log" 2>&1 || rc=$?
  fi
  echo "[$(date '+%F %T')] done $method $shift s$seed exit=$rc in $(( $(date +%s) - t0 ))s" >> "$LOG/pair_srv_queue.log"
}

( one 0 base desync50 45; one 0 base desync50 46; one 0 center desync50 45; one 0 center desync50 46 ) &
P0=$!
( one 1 base desync100 45; one 1 base desync100 46; one 1 center desync100 45; one 1 center desync100 46 ) &
P1=$!
wait $P0 $P1
echo "TRAIN_DONE $(date '+%F %T')" > "$LOG/PAIR_TRAIN_DONE.txt"
echo "[$(date '+%F %T')] TRAIN_DONE" >> "$LOG/pair_srv_queue.log"

# ---- 自动评估 + 汇总（s42 的 predictions 不在服务器，会 skip；其 json 已在仓库）----
"$PY" "$S/eval_pair_5seed.py" --seeds 42,43,44,45,46 >> "$LOG/pair_srv_eval.log" 2>&1
"$PY" "$S/build_center_nseed.py" --seeds 42,43,44,45,46 >> "$LOG/pair_srv_eval.log" 2>&1
echo "PAIR_DONE $(date '+%F %T')" > "$LOG/PAIR_DONE.txt"
echo "[$(date '+%F %T')] PAIR_DONE" >> "$LOG/pair_srv_queue.log"
