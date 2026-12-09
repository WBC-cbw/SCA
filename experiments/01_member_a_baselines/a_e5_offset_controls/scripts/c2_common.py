#!/usr/bin/env python3
"""A-E5 C2：反向设备验证（device02/04 -> device01）的公共协议与指标。

固定口径：step1、first/stable NTGE、5000 条截尾、N_total@stable = stable + 实际
target_adapt 条数。均值只来自 target_adapt 的 X 的全局标量均值。
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
A5 = HERE.parent
A4 = A5.parents[0] / "a_e4_real_device"
sys.path.insert(0, str(A4 / "scripts"))
from xmega_common import (ROOT, XMEGACNN, calibration_stats, first_ntge,  # noqa: E402
                          ge_curve, load_device, stable_ntge)

C2 = A5 / "results/c2_reverse"
TARGET = "device01"
BUDGETS = (1, 10, 100)
METHOD_ORDER = ("source_only", "mean1", "mean10", "mean100", "cdpa_mmd")


def load_c2_protocol(source_device: str, target_device: str = TARGET):
    """返回源/目标原始数组，以及按源设备 source_train 统计量归一化的数组。"""
    src = load_device(source_device)
    tgt = load_device(target_device)
    xs_raw = src["X_train"][:20000].astype(np.float32)
    xv_raw = src["X_train"][20000:25000].astype(np.float32)
    xa_src_raw = src["X_attack"].astype(np.float32)
    xa_tgt_raw = tgt["X_attack"].astype(np.float32)
    adapt_raw = tgt["X_train"].astype(np.float32)
    mean = float(xs_raw.mean())
    std = float(xs_raw.std())
    norm = lambda a: (((a.astype(np.float32) - mean) / std)[:, None, :])
    data = {
        "source_device": source_device, "target_device": target_device,
        "source_train_x": norm(xs_raw),
        "source_train_y": src["Y_train"][:20000].astype(np.int64),
        "source_val_x": norm(xv_raw),
        "source_val_y": src["Y_train"][20000:25000].astype(np.int64),
        "source_attack_y": src["Y_attack"].astype(np.int64),
        "source_attack_plaintext": src["plaintexts_attack"].reshape(-1).astype(np.uint8),
        "source_key": int(src["key"]),
        "target_adapt_raw": adapt_raw,
        "target_attack_raw": xa_tgt_raw,
        "target_attack_y": tgt["Y_attack"].astype(np.int64),
        "target_attack_plaintext": tgt["plaintexts_attack"].reshape(-1).astype(np.uint8),
        "target_key": int(tgt["key"]),
        "norm_mean": mean, "norm_std": std,
        "source_train_raw_mean": mean, "source_train_raw_std": std,
        "target_adapt_raw_mean": float(adapt_raw.mean()),
        "target_adapt_raw_std": float(adapt_raw.std()),
        "target_attack_raw_mean": float(xa_tgt_raw.mean()),
        "target_attack_raw_std": float(xa_tgt_raw.std()),
        "source_train_shape": list(xs_raw.shape),
        "source_val_shape": list(xv_raw.shape),
        "target_adapt_shape": list(adapt_raw.shape),
        "target_attack_shape": list(xa_tgt_raw.shape),
    }
    data["source_only_target_x"] = ((xa_tgt_raw - mean) / std)[:, None, :]
    return data


def metrics(probs: np.ndarray, y: np.ndarray, pt: np.ndarray, key: int,
            budget: int, prior=None) -> dict:
    curve = ge_curve(probs, pt, key, step=1, prior=prior)
    first = first_ntge(curve)
    stable = stable_ntge(curve)
    at = {q: next((g for t, g in curve if t == q), None)
          for q in (1, 5, 10, 20, 50, 100)}
    cal = calibration_stats(probs, y)
    base = stable if stable is not None else 5000
    return {
        "accuracy": cal["accuracy"], "ece_15bin": cal["ece_15bin"],
        "top1_share": cal["top1_share"],
        "mean_entropy_nats": cal["mean_entropy_nats"],
        "confident_wrong_ge_0.9": cal["confident_wrong_ge_0.9"],
        "ntge_first_step1": first, "ntge_stable_step1": stable,
        "ge1": at[1], "ge5": at[5], "ge10": at[10], "ge20": at[20],
        "ge50": at[50], "ge100": at[100],
        "ge5000": curve[-1][1] if curve else None,
        "target_adapt_used": budget,
        "n_total_stable": base + budget,
        "censored": stable is None,
        "curve": [[int(t), int(g)] for t, g in curve],
    }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = fields or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_source_model(source_device: str, seed: int, device: str):
    import torch
    ckpt = ROOT / "outputs/models/a_e5_c2" / f"source_rev_{source_device}_s{seed}" / "ckpt.pt"
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    model = XMEGACNN(num_classes=9).to(device)
    sd = torch.load(str(ckpt), map_location=device, weights_only=False)["model"]
    model.load_state_dict(sd)
    model.eval()
    return model, ckpt
