#!/bin/bash
# 服务器 GPU 于 2026-12-04 06:50 因自动 apt 升级（580.178.04 -> 580.196.07）
# 进入 NVML driver/library mismatch；内核模块需重启才更新。
# 本脚本由 cron 每 5 分钟调用：GPU 一恢复就启动 5-seed 配对队列并自删 cron。
LOG=/data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/logs
S=/data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/scripts
PY=/data/ai4sci4/uda_sca_2026/venv2/bin/python
NVK=$(cat /sys/module/nvidia/version 2>/dev/null || echo "")
if [ "$NVK" = "580.178.04" ] && [ -d /data/ai4sci4/uda_sca_2026/nv178 ]; then
  export LD_LIBRARY_PATH="/data/ai4sci4/uda_sca_2026/nv178:${LD_LIBRARY_PATH:-}"
fi
mkdir -p "$LOG"
[ -f "$LOG/PAIR_DONE.txt" ] && exit 0
[ -f "$LOG/PAIR_TRAIN_DONE.txt" ] && exit 0
pgrep -f run_pair_5seed.sh >/dev/null 2>&1 && exit 0
if "$PY" -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
  echo "[$(date '+%F %T')] GPU available -> launching run_pair_5seed.sh" >> "$LOG/cron_watch.log"
  crontab -l 2>/dev/null | grep -v gpu_watch_launch | crontab - 2>/dev/null
  cd /data/ai4sci4/uda_sca_2026/work || exit 1
  nohup bash "$S/run_pair_5seed.sh" >> "$LOG/pair_srv_nohup.log" 2>&1 &
else
  echo "[$(date '+%F %T')] GPU down (NVML mismatch), waiting" >> "$LOG/cron_watch.log"
fi
