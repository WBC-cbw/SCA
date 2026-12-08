#!/bin/bash
# A-E4 S=50 pilot：只验证“S=100 是否过大”，不进入 36-run 主矩阵。
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
PY=/data/ai4sci4/uda_sca_2026/venv2/bin/python
GPU="$1"; TARGET="$2"
echo "[pilot start] GPU=$GPU target=$TARGET $(date '+%F %T')"
run() {
  local name="$1"; shift
  if [ -f "results/runs/$name/predictions_attack.npy" ]; then
    echo "[skip] $name"; return 0
  fi
  echo "[start] $name $(date '+%F %T')"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/train_adapt.py "$@" > "logs/$name.log" 2>&1
  echo "[end] $name rc=$? $(date '+%F %T')"
}
run "aug_only_${TARGET}_s42_aug50" --method aug_only --target "$TARGET" --seed 42 --shift-aug-max 50 --shift-aug-warmup 15 --shift-aug-mode edge --tag aug50
run "aug_mmd_${TARGET}_s42_aug50"  --method aug_mmd  --target "$TARGET" --seed 42 --shift-aug-max 50 --shift-aug-warmup 15 --shift-aug-mode edge --tag aug50
echo "[pilot done] GPU=$GPU target=$TARGET $(date '+%F %T')"
