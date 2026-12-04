#!/usr/bin/env python3
"""Gated Center-CMMD 评估：扫描 results_gated/ 下的 run，算标准 GE/NTGE/SR。

与 evaluate_a_e3.py 同口径（GE 曲线 step=100、byte=2，NTGE 分首次/稳定，双成本口径），
但不需要硬编码方法清单：任何含 predictions_attack.npy 的 run 目录都会被评估。
run 名需含 desync50/desync100 与 s<seed>。
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parents[1]
DATA = Path("D:/sca_project/ASCAD_data")
SHIFTS = {"desync50": DATA / "ASCAD_desync50.h5",
          "desync100": DATA / "ASCAD_desync100.h5"}
N_ADAPT = 45000
BYTE = 2


def load_eval():
    spec = importlib.util.spec_from_file_location(
        "ev", str(ROOT / "experiments/cdan-sca-diagnosis/scripts/evaluate_ascad.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev


def attack_meta(shift):
    """返回 (plaintext (N,16), key (1,16))，与 evaluate_ascad.py::ranks 的期望一致。"""
    with h5py.File(SHIFTS[shift], "r") as f:
        meta = np.array(f["Attack_traces/metadata"])
    pt = np.asarray(meta["plaintext"])
    key = np.asarray(meta["key"])[:1]
    return pt, key


def summary_from_curve(curve, adapted=True):
    ge_at = {n: r for n, r in curve}
    zeros = [n for n, r in curve if r == 0]
    ntge_first = zeros[0] if zeros else None
    ntge_stable = None
    if zeros and curve[-1][1] == 0:
        tail_start = None
        for n, r in reversed(curve):
            if r == 0:
                tail_start = n
            else:
                break
        ntge_stable = tail_start
    return {
        "ntge_first": ntge_first,
        "ntge_stable": ntge_stable,
        "ge_at_1000": ge_at.get(1000),
        "ge_at_2000": ge_at.get(2000),
        "ge_at_5000": ge_at.get(5000),
        "ge_at_10000": ge_at.get(10000),
        "min_ge": int(min(r for _, r in curve)),
        "final_ge": int(curve[-1][1]),
        "n_zero_points": len(zeros),
        "transient_only": bool(zeros) and curve[-1][1] != 0,
        "sr_at_1000": int(ge_at.get(1000, 255) == 0),
        "sr_at_10000": int(ge_at.get(10000, 255) == 0),
        "n_attack_at_ge1": ntge_first,
        "n_total_at_ge1": (ntge_first + N_ADAPT) if ntge_first is not None else None,
        "n_attack_at_stable_ge0": ntge_stable,
        "n_total_at_stable_ge0": (ntge_stable + N_ADAPT) if ntge_stable is not None else None,
        "n_adapt": N_ADAPT,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results_gated"))
    ap.add_argument("--out", default="")
    ap.add_argument("--step", type=int, default=100)
    args = ap.parse_args()
    res_root = Path(args.results)
    out_dir = Path(args.out) if args.out else res_root / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    ev = load_eval()

    runs = sorted([d for d in res_root.iterdir()
                   if d.is_dir() and (d / "predictions_attack.npy").exists()])
    if not runs:
        print(f"[warn] no runs with predictions under {res_root}")
        return
    metas = {s: attack_meta(s) for s in SHIFTS}
    rows = []
    for d in runs:
        name = d.name
        m = re.search(r"(desync50|desync100)", name)
        s = re.search(r"_s(\d+)", name)
        if not m or not s:
            print(f"[skip] {name}: cannot parse shift/seed")
            continue
        shift, seed = m.group(1), int(s.group(1))
        probs = np.load(d / "predictions_attack.npy")
        pt, key = metas[shift]
        curve = ev.ranks(probs, pt, key, BYTE, args.step)
        rec = {"run": name, "shift": shift, "seed": seed}
        true_lab = ev.SBOX[(pt[:, BYTE] ^ int(key[0, BYTE]))]
        rec["attack_acc"] = float((probs.argmax(1) == true_lab).mean())
        rec.update(summary_from_curve(curve))
        rows.append(rec)
        print(json.dumps({k: rec[k] for k in ("run", "ntge_first", "ntge_stable",
                                              "ge_at_10000", "transient_only")}),
              flush=True)
        meta_path = d / "run_meta.json"
        if meta_path.exists():
            mm = json.loads(meta_path.read_text(encoding="utf-8"))
            hist = d / "history.json"
            if hist.exists():
                h = json.loads(hist.read_text(encoding="utf-8"))
                if h.get("gate_frac"):
                    rec["gate_frac_mean"] = float(np.mean(h["gate_frac"]))
                    ga = [x for x in h.get("gated_acc") or [] if x is not None]
                    rec["gated_acc_mean"] = float(np.mean(ga)) if ga else None
            rec["train_seconds"] = mm.get("train_seconds")
            rec["attack_acc"] = rec["attack_acc"] if rec["attack_acc"] is not None \
                else mm.get("final_attack_acc")

    fields = ["run", "shift", "seed", "ntge_first", "ntge_stable", "ge_at_1000",
              "ge_at_2000", "ge_at_5000", "ge_at_10000", "min_ge", "final_ge",
              "n_zero_points", "transient_only", "sr_at_1000", "sr_at_10000",
              "n_attack_at_ge1", "n_total_at_ge1", "n_attack_at_stable_ge0",
              "n_total_at_stable_ge0", "attack_acc", "gate_frac_mean",
              "gated_acc_mean", "train_seconds"]
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"\n[written] {out_dir/'summary.csv'} ({len(rows)} runs)", flush=True)


if __name__ == "__main__":
    main()
