#!/usr/bin/env python3
"""5-seed 配对评估：base CDPA-MMD 与 Center-CMMD 在同一批 seeds 上评。

口径与 evaluate_center.py / evaluate_a_e3.py 完全一致（复用 evaluate_ascad.py::ranks，
step=100，byte=2，N_total = N_attack + 45000）。

用法（服务器 work 目录下；数据路径是 "D:/sca_project/..." 相对路径，需要 work 下有同名链接）：
  python eval_pair_5seed.py --seeds 42,43,44,45,46 --shifts desync50,desync100

输出：
  results/eval/<shift>/cdpa_<shift>_s<seed>.json
  results_center/eval/<shift>/cdpa_center_<shift>_s<seed>.json
  以及两个根下的 pair_summary.csv（只含本次评估的 run）
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parents[1]


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


A3 = load_mod(HERE / "scripts/evaluate_a_e3.py", "ev_a3")

# (方法名, results 根, run 前缀)
PAIRS = [
    ("cdpa_mmd", HERE / "results", "cdpa"),
    ("center_cmmd", HERE / "results_center", "cdpa_center"),
]

FIELDS = ["shift", "method", "run", "seed", "ntge_first", "ntge_stable",
          "ge_at_1000", "ge_at_2000", "ge_at_5000", "ge_at_10000", "min_ge",
          "final_ge", "n_zero_points", "transient_only", "sr_at_1000",
          "sr_at_10000", "n_attack_at_ge1", "n_total_at_ge1",
          "n_attack_at_stable_ge0", "n_total_at_stable_ge0", "attack_accuracy",
          "mean_max_softmax", "mean_entropy_nats", "train_seconds",
          "sec_per_epoch_mean", "oracle_class_labels", "beta"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--shifts", default="desync50,desync100")
    ap.add_argument("--step", type=int, default=100)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    shifts = [s for s in args.shifts.split(",") if s]
    EA = A3.load_eval_module()

    all_rows = {}
    for shift in shifts:
        dataset = A3.SHIFTS[shift]
        with h5py.File(dataset, "r") as h:
            meta = np.asarray(h["Attack_traces/metadata"])
        plaintext = np.asarray(meta["plaintext"])
        key = np.asarray(meta["key"])
        labels = A3.SBOX[np.bitwise_xor(plaintext[:, A3.BYTE],
                                        np.uint8(int(key[0, A3.BYTE])))].astype(np.int64)
        for method, root, prefix in PAIRS:
            for seed in seeds:
                run = f"{prefix}_{shift}_s{seed}"
                run_dir = root / run
                pred = run_dir / "predictions_attack.npy"
                if not pred.exists():
                    print(f"[skip] {run}: no predictions", flush=True)
                    continue
                probs = np.load(pred)
                assert probs.shape[1] == 256, probs.shape
                curve = EA.ranks(probs, plaintext, key, A3.BYTE, args.step)
                rec = A3.summary_from_curve(curve, adapted=True)
                p = np.clip(probs, 1e-12, 1.0)
                rmeta = A3.read_json(run_dir / "run_meta.json") or {}
                rec.update({
                    "shift": shift, "method": method, "run": run, "seed": seed,
                    "dataset": str(dataset), "predictions": str(pred),
                    "n_attack_traces": int(len(probs)), "step": args.step,
                    "target_byte": A3.BYTE,
                    "real_key_byte": int(key[0, A3.BYTE]),
                    "attack_accuracy": round(float((probs.argmax(1) == labels).mean()), 6),
                    "mean_max_softmax": round(float(probs.max(1).mean()), 6),
                    "mean_entropy_nats": round(float(-(p * np.log(p)).sum(1).mean()), 6),
                    "train_seconds": (rmeta or {}).get("train_seconds"),
                    "sec_per_epoch_mean": (rmeta or {}).get("sec_per_epoch_mean"),
                    "oracle_class_labels": (rmeta or {}).get("oracle_class_labels"),
                    "beta": (rmeta or {}).get("beta"),
                    "ge_curve": [{"traces": int(n), "ge": int(g)} for n, g in curve],
                })
                out_dir = root / "eval" / shift
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"{run}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
                all_rows.setdefault(str(root), []).append(rec)
                print(f"[{method:12s}] {shift:9s} s{seed} first={str(rec['ntge_first']):6s} "
                      f"stable={str(rec['ntge_stable']):6s} GE@10k={str(rec['ge_at_10000']):4s} "
                      f"acc={rec['attack_accuracy']:.4f}", flush=True)

    for root_s, rows in all_rows.items():
        out = Path(root_s) / "pair_summary.csv"
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"wrote {out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
