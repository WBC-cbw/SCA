#!/usr/bin/env python3
"""P345 导出：逐 run 计算 GE 曲线与关键指标，供本地聚合绘图。

扫描给定结果根目录下的所有 run 子目录，要求存在 predictions_attack.npy。
输出单个 JSON：{run_name: {meta..., metrics, curve:[[t,rank],...]}}
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]          # .../repo
DATA_ROOT = Path(os.environ.get("SCA_DATA_ROOT", "D:/sca_project/ASCAD_data"))
SHIFT_FILES = {
    "desync50": DATA_ROOT / "ASCAD_desync50.h5",
    "desync100": DATA_ROOT / "ASCAD_desync100.h5",
}
CENSOR = 10000


def _load(path, name):
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location(name, str(path))
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lookup(curve, k):
    for t, r in curve:
        if int(t) == k:
            return int(r)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ev = _load(ROOT / "experiments/cdan-sca-diagnosis/scripts/evaluate_ascad.py", "ev")
    e0 = _load(ROOT / "experiments/00_common_e0/scripts/train_e0_torch.py", "e0")
    sbox = e0.AES_Sbox

    labels = {}
    for sh, fp in SHIFT_FILES.items():
        with h5py.File(fp, "r") as f:
            meta = np.asarray(f["Attack_traces/metadata"])
            key = np.asarray(f["Profiling_traces/metadata"]["key"])
        pt = np.asarray(meta["plaintext"])
        labels[sh] = (sbox[np.bitwise_xor(pt[:, 2], int(key[0, 2]))].astype(np.int64), pt, key)

    out = {}
    for root in args.results:
        rp = Path(root)
        if not rp.is_dir():
            print(f"[skip] {rp} not a dir", flush=True)
            continue
        for d in sorted(rp.iterdir()):
            if not d.is_dir():
                continue
            pred_p = d / "predictions_attack.npy"
            meta_p = d / "run_meta.json"
            if not pred_p.exists() or not meta_p.exists():
                print(f"[skip] {d.name}: no predictions/meta", flush=True)
                continue
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            sh = meta.get("shift")
            if sh not in SHIFT_FILES:
                print(f"[skip] {d.name}: bad shift {sh}", flush=True)
                continue
            probs = np.load(pred_p)
            y, pt, key = labels[sh]
            curve = ev.ranks(probs, pt, key, 2, step=100)
            zero = [t for t, r in curve if r == 0]
            _m = re.match(r"^(cdpa|dann|cdan)_(desync\d+)_s(\d+)_(.+)$", d.name)
            tag = _m.group(4) if _m else meta.get("tag")
            rec = {
                "run": d.name, "shift": sh, "seed": meta.get("seed"),
                "method": meta.get("method"), "tag": tag,
                "shift_aug_max": meta.get("shift_aug_max", 0),
                "shift_aug_warmup": meta.get("shift_aug_warmup", 0),
                "shift_aug_curriculum": bool(tag and tag.endswith("cur")),
                "shift_aug_mode": meta.get("shift_aug_mode"),
                "train_seconds": meta.get("train_seconds"),
                "sec_per_epoch_mean": meta.get("sec_per_epoch_mean"),
                "lambda_mmd": meta.get("lambda_mmd"),
                "lambda_adv": meta.get("lambda_adv"),
                "target_adapt": int(meta.get("target_adapt") or 0),
                "attack_acc": float((probs.argmax(1) == y).mean()),
                "ntge_first": int(zero[0]) if zero else CENSOR,
                "min_ge": int(min(r for _, r in curve)),
                "stable_hit": bool(zero) and lookup(curve, CENSOR) == 0,
                "ge@100": lookup(curve, 100), "ge@500": lookup(curve, 500),
                "ge@1000": lookup(curve, 1000), "ge@2000": lookup(curve, 2000),
                "ge@5000": lookup(curve, 5000), "ge@10000": lookup(curve, 10000),
                "curve": [[int(t), int(r)] for t, r in curve],
            }
            st = None
            for t, r in curve:
                if all(rr == 0 for tt, rr in curve if tt >= t):
                    st = int(t)
                    break
            rec["ntge_stable"] = st if st is not None else CENSOR
            rec["n_total_ge1"] = (rec["ntge_first"] + rec["target_adapt"]
                                  if rec["ntge_first"] < CENSOR else None)
            out[d.name] = rec
            print(f"[ok] {d.name} first={rec['ntge_first']} stable={rec['ntge_stable']} "
                  f"ge10k={rec['ge@10000']}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[export] {len(out)} runs -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
