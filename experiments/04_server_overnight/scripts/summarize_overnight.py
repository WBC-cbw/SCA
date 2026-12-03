#!/usr/bin/env python3
"""夜间服务器队列的统一评估：扫描结果目录里的 predictions_attack.npy，算 GE/NTGE/SR。

口径与 evaluate_ascad.py / evaluate_b_e3.py 完全一致：
  ranks(probs, plaintext, key, byte=2, step=100) → key rank 随攻击轨迹数
  NTGE_first  = 首个 GE==0 的轨迹数（没有 → None，截尾 10000）
  NTGE_stable = 首个「之后全部为 0」的轨迹数（没有 → None）
  GE@k        = 该轨迹数处的 key rank
所有 run 的 attack 集都是 desync Attack[0:10000]，标签 = Sbox[pt[2] ^ key[2]]。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]  # .../repo
SHIFT_FILES = {
    "desync50": "D:/sca_project/ASCAD_data/ASCAD_desync50.h5",
    "desync100": "D:/sca_project/ASCAD_data/ASCAD_desync100.h5",
}
CENSOR = 10000


def ranks_fn():
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location(
        "ev", str(ROOT / "experiments/cdan-sca-diagnosis/scripts/evaluate_ascad.py"))
    ev = module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev.ranks


def sbox():
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location(
        "e0", str(ROOT / "experiments/00_common_e0/scripts/train_e0_torch.py"))
    e0 = module_from_spec(spec)
    spec.loader.exec_module(e0)
    return e0.AES_Sbox


def attack_labels(shift):
    with h5py.File(SHIFT_FILES[shift], "r") as f:
        meta = np.asarray(f["Attack_traces/metadata"])
        key = np.asarray(f["Profiling_traces/metadata"]["key"])
    pt = np.asarray(meta["plaintext"])
    kb = int(key[0, 2])
    return sbox()[np.bitwise_xor(pt[:, 2], kb)].astype(np.int64), pt, key


def lookup(curve, k):
    for t, r in curve:
        if int(t) == k:
            return int(r)
    return None


def summarize_run(run_dir: Path, ranks) -> dict:
    meta_p = run_dir / "run_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    shift = meta.get("shift")
    if shift not in SHIFT_FILES:
        return {"run": run_dir.name, "skip": "no shift in run_meta"}
    pred_p = run_dir / "predictions_attack.npy"
    if not pred_p.exists():
        return {"run": run_dir.name, "skip": "no predictions"}
    probs = np.load(pred_p)
    y, pt, key = attack_labels(shift)
    curve = ranks(probs, pt, key, 2, step=100)
    rec = {"run": run_dir.name, "shift": shift, "seed": meta.get("seed"),
           "variants": meta.get("variants"), "beta": meta.get("beta"),
           "tau": meta.get("tau"), "proto_layer": meta.get("proto_layer"),
           "train_seconds": meta.get("train_seconds"),
           "attack_acc": float((probs.argmax(1) == y).mean()),
           "valid_steps": int(len(curve))}
    zero = [t for t, r in curve if r == 0]
    rec["ntge_first"] = int(zero[0]) if zero else CENSOR
    rec["stable_hit"] = bool(zero) and lookup(curve, CENSOR) == 0
    rec["ntge_stable"] = None
    for t, r in curve:
        if all(rr == 0 for tt, rr in curve if tt >= t):
            rec["ntge_stable"] = int(t)
            break
    rec["ntge_stable"] = rec["ntge_stable"] if rec["ntge_stable"] is not None else CENSOR
    rec["min_ge"] = int(min(r for _, r in curve))
    for k in (100, 500, 1000, 2000, 5000, 10000):
        rec[f"ge@{k}"] = lookup(curve, k)
    nt = rec["ntge_first"]
    rec["n_total_ge1"] = (nt + int(meta.get("target_adapt") or 0)) if nt < CENSOR else None
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    ranks = ranks_fn()
    rows = []
    for root in args.results:
        for d in sorted(Path(root).iterdir()):
            if not d.is_dir():
                continue
            rec = summarize_run(d, ranks)
            rows.append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
    out = Path(args.out) if args.out else Path(args.results[0]) / "summary_overnight.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"runs": rows, "censor": CENSOR,
               "note": "ntge_* 截尾 10000；n_total_ge1 = ntge_first + target_adapt"}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[summary] wrote {out} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
