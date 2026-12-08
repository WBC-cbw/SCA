#!/usr/bin/env python3
"""A-E5 任务 B：ASCAD fixed -> desync50/100 的目标全局标量均值/仿射控制。

只做预处理 + 源模型推理，不训练。保持 B-E1 的原始 int8 输入。
均值定义（与 A-E4 同构，均为全局标量）：
  mu_s = mean(source_train raw)
  mu_t = mean(target_adapt[:n] raw)
  mean control: x' = x - (mu_t - mu_s)
  affine:       x' = (x - mu_t) / sd_t * sd_s + mu_s
target_attack 不参与 mu_t/sd_t 估计。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
A5 = HERE.parent
ROOT = A5.parents[2]
A4 = A5.parents[0] / "a_e4_real_device"
sys.path.insert(0, str(A4 / "scripts"))
sys.path.insert(0, str(ROOT / "experiments/00_common_e0/scripts"))
from train_e0_torch import OfficialCNN  # noqa: E402

sys.path.insert(0, str(ROOT / "experiments/cdan-sca-diagnosis/scripts"))
from evaluate_ascad import SBOX, ranks  # noqa: E402

DATA_CANDIDATES = [Path("D:/sca_project/ASCAD_data"), Path("/data/ai4sci4/uda_sca_2026/data")]
TARGET_BYTE = 2
STEPS = (100,)


def stable_ntge(curve):
    if not curve or curve[-1][1] != 0:
        return None
    start = curve[-1][0]
    for traces, rank in reversed(curve):
        if rank != 0:
            break
        start = traces
    return int(start)


def first_ntge(curve):
    return next((int(n) for n, r in curve if r == 0), None)


def calibration(probs, labels):
    p = probs.astype(np.float64)
    pred = p.argmax(1); conf = p.max(1); correct = pred == labels
    ece = 0.0; bins = np.linspace(0.0, 1.0, 16)
    for i in range(15):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum():
            ece += abs(correct[m].mean() - conf[m].mean()) * m.sum() / len(labels)
    return {"accuracy": float(correct.mean()), "ece_15bin": float(ece),
            "confident_wrong_ge_0.9": float(np.mean((conf >= 0.9) & (~correct))),
            "top1_share": float(np.bincount(pred, minlength=256).max() / len(labels)),
            "mean_entropy_nats": float(np.mean(-(p * np.log(np.clip(p, 1e-12, 1))).sum(1)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shifts", default="desync50,desync100")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--budgets", default="1,10,100,500,45000")
    ap.add_argument("--out-json", default=str(A5 / "results/ascad_mean_controls_raw.json"))
    ap.add_argument("--out-csv", default=str(A5 / "results/ascad_mean_controls.csv"))
    args = ap.parse_args()
    data_dir = next((p for p in DATA_CANDIDATES if (p / "ASCAD.h5").exists()), None)
    if data_dir is None:
        raise FileNotFoundError("ASCAD_data not found")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with h5py.File(data_dir / "ASCAD.h5", "r") as f:
        src_x = f["Profiling_traces/traces"][:50000].astype(np.float64)
    mu_s, sd_s = float(src_x[:45000].mean()), float(src_x[:45000].std())
    shifts = [s.strip() for s in args.shifts.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    budgets = [int(x) for x in args.budgets.split(",") if x.strip()]
    rows = []
    for seed in seeds:
        model = OfficialCNN(num_classes=256).to(device)
        model.load_state_dict(torch.load(str(ROOT / "outputs/models/b_e1" / f"cnn_s{seed}" / "ckpt.pt"),
                                         map_location=device, weights_only=True))
        model.eval()
        for shift in shifts:
            with h5py.File(data_dir / f"ASCAD_{shift}.h5", "r") as f:
                adapt = f["Profiling_traces/traces"][:45000].astype(np.float32)
                attack = f["Attack_traces/traces"][:10000].astype(np.float32)
                meta = np.asarray(f["Attack_traces/metadata"][:10000])
                plaintext = np.asarray(meta["plaintext"]); key = np.asarray(meta["key"])
                y_attack = SBOX[np.bitwise_xor(plaintext[:, TARGET_BYTE], key[0, TARGET_BYTE])].astype(np.int64)
            mu_t_full, sd_t_full = float(adapt.mean()), float(adapt.std())
            with torch.no_grad():
                xb = torch.from_numpy(attack[:, None, :]).to(device)
                probs_raw = torch.softmax(model(xb), 1).cpu().numpy()
            curve = ranks(probs_raw, plaintext, key, TARGET_BYTE, 100)
            cal = calibration(probs_raw, y_attack)
            rows.append({"shift": shift, "seed": seed, "method": "source_only",
                         "budget": 0, "mu_t": None, "sd_t": None, "mu_s": mu_s, "sd_s": sd_s,
                         "ntge_first": first_ntge(curve), "ntge_stable": stable_ntge(curve),
                         "ge_at_10000": curve[-1][1], "n_total": (stable_ntge(curve) or 10000),
                         **cal})
            for n in budgets:
                mu_t = float(adapt[:n].mean())
                x = attack - (mu_t - mu_s)
                with torch.no_grad():
                    xb = torch.from_numpy(x[:, None, :]).to(device)
                    probs = torch.softmax(model(xb), 1).cpu().numpy()
                curve = ranks(probs, plaintext, key, TARGET_BYTE, 100)
                cal = calibration(probs, y_attack)
                stable = stable_ntge(curve)
                rows.append({"shift": shift, "seed": seed, "method": "mean_scalar",
                             "budget": n, "mu_t": mu_t, "sd_t": None, "mu_s": mu_s, "sd_s": sd_s,
                             "ntge_first": first_ntge(curve), "ntge_stable": stable,
                             "ge_at_10000": curve[-1][1],
                             "n_total": (stable if stable is not None else 10000) + n, **cal})
                print(shift, seed, "mean n", n, "NTGE", stable, "acc", round(cal["accuracy"], 4),
                      flush=True)
            # affine only at full budget (and 1 for completeness)
            for n in (1, 45000):
                mu_t = float(adapt[:n].mean()); sd_t = float(adapt[:n].std())
                x = (attack - mu_t) / sd_t * sd_s + mu_s
                with torch.no_grad():
                    xb = torch.from_numpy(x[:, None, :]).to(device)
                    probs = torch.softmax(model(xb), 1).cpu().numpy()
                curve = ranks(probs, plaintext, key, TARGET_BYTE, 100)
                cal = calibration(probs, y_attack)
                stable = stable_ntge(curve)
                rows.append({"shift": shift, "seed": seed, "method": "mean_std_affine",
                             "budget": n, "mu_t": mu_t, "sd_t": sd_t, "mu_s": mu_s, "sd_s": sd_s,
                             "ntge_first": first_ntge(curve), "ntge_stable": stable,
                             "ge_at_10000": curve[-1][1],
                             "n_total": (stable if stable is not None else 10000) + n, **cal})
                print(shift, seed, "affine n", n, "NTGE", stable, "acc", round(cal["accuracy"], 4),
                      flush=True)
    Path(args.out_json).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    fields = list(rows[0].keys())
    with Path(args.out_csv).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print("wrote", args.out_csv, len(rows))


if __name__ == "__main__":
    main()
