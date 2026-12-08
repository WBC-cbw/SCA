#!/bin/bash
# A-E4 适应训练队列（单 GPU 串行）；已完成的 run 自动跳过。
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
PY=/data/ai4sci4/uda_sca_2026/venv2/bin/python
mkdir -p logs results/runs
GPU="$1"
echo "[queue start] GPU=$GPU $(date '+%F %T')"
run() {
  local name="$1"; shift
  if [ -f "results/runs/$name/predictions_attack.npy" ]; then
    echo "[skip] $name $(date '+%F %T')"; return 0
  fi
  echo "[start] $name $(date '+%F %T')"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/train_adapt.py "$@" > "logs/$name.log" 2>&1
  local rc=$?
  echo "[done] $name rc=$rc $(date '+%F %T')"
  return $rc
}

# GPU1：d04 的 CDPA-MMD / Aug+MMD，d02 的 Aug only / DANN / CDAN-SCA
for s in 42 43 44; do run "cdpa_mmd_device04_s$s" --method cdpa_mmd --target device04 --seed $s; done
for s in 42 43 44; do run "aug_mmd_device04_s$s"  --method aug_mmd  --target device04 --seed $s --shift-aug-max 100 --shift-aug-warmup 15 --shift-aug-mode edge; done
for s in 42 43 44; do run "aug_only_device02_s$s" --method aug_only --target device02 --seed $s --shift-aug-max 100 --shift-aug-warmup 15 --shift-aug-mode edge; done
for s in 42 43 44; do run "dann_device02_s$s"     --method dann     --target device02 --seed $s; done
for s in 42 43 44; do run "cdan_sca_device02_s$s" --method cdan_sca --target device02 --seed $s; done
echo "[queue done] GPU1 $(date '+%F %T')"
