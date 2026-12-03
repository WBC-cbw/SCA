#!/bin/bash
set -u
export LC_ALL=C
export CUDA_VISIBLE_DEVICES=1
export TMPDIR=/data/ai4sci4/uda_sca_2026/tmp
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/data/ai4sci4/uda_sca_2026/tmp/mpl
B=/data/ai4sci4/uda_sca_2026
cd "$B/work" || exit 1
PY=$B/venv2/bin/python
A3=$B/repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/scripts
RUNS=$B/work/runs/diag_aug
MODELS=$B/models/diag_aug
mkdir -p "$RUNS" "$MODELS"
run() {
  tag=$1; shift
  echo "=== $tag $(date '+%T')" | tee -a $B/logs/diag_aug.log
  "$PY" "$A3/train_cdpa.py" --shift desync50 --seed 42 --epochs 6 \
    --probe-traces 200 --probe-every 6 --attack-acc-every 6 --save-every 99 \
    --out-root "$RUNS" --models-root "$MODELS" --tag "$tag" "$@" \
    >> "$B/logs/diag_$tag.log" 2>&1
  echo "=== $tag rc=$? $(date '+%T')" | tee -a $B/logs/diag_aug.log
}
run warm15f50 --shift-aug-max 150 --shift-aug-warmup 15 --shift-aug-frac 0.5
run warm15f100 --shift-aug-max 100 --shift-aug-warmup 15 --shift-aug-frac 1.0
run warm30f100 --shift-aug-max 150 --shift-aug-warmup 30 --shift-aug-frac 1.0
echo "[diag] ALL DONE $(date '+%F %T')" | tee -a $B/logs/diag_aug.log
touch $B/logs/DIAG_AUG_DONE.txt
