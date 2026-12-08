#!/usr/bin/env python3
"""A-E4：XMEGA 真实设备数据的解压、标签复核与 NPZ 打包。

输入：D:/sca_project/CDPA_data/XMEGA/device0{1..8}_dataset.zip
输出：D:/sca_project/xmega_npz/device0{i}.npz（X_train/Y_train/plaintexts_train/
      X_attack/Y_attack/plaintexts_attack/key），以及 results/data_audit.json

标签语义：Y = HW(Sbox[plaintext XOR key])（9 类 0-8）。
本脚本对每个设备暴力搜索 key in 0..255，要求 train 与 attack 的标签同时 100% 匹配；
不依赖任何预置 key 说明。
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np

SRC = Path("D:/sca_project/CDPA_data/XMEGA")
OUT = Path(__file__).resolve().parents[4] / "outputs/data/xmega_npz"
AUDIT = Path(__file__).resolve().parents[1] / "results" / "data_audit.json"

SBOX = np.array([
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
], dtype=np.uint8)
HW = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def load_zip(path: Path) -> dict:
    with zipfile.ZipFile(path) as z:
        out = {}
        for n in z.namelist():
            if n.endswith(".npy"):
                out[n.rsplit("/", 1)[-1][:-4]] = np.load(io.BytesIO(z.read(n)))
        return out


def verify_key(plain: np.ndarray, y: np.ndarray, key: int) -> float:
    return float((HW[SBOX[np.bitwise_xor(plain.reshape(-1), key)]] == y).mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audit = {}
    for i in range(1, 9):
        d = load_zip(SRC / f"device0{i}_dataset.zip")
        xtr = d["X_train"].astype(np.float32)
        ytr = d["Y_train"].astype(np.uint8)
        ptr = d["plaintexts_train"].astype(np.uint8).reshape(-1)
        xa = d["X_attack"].astype(np.float32)
        ya = d["Y_attack"].astype(np.uint8)
        pa = d["plaintexts_attack"].astype(np.uint8).reshape(-1)
        if xtr.ndim != 2 or xtr.shape != (25000, 500):
            raise RuntimeError(f"device0{i} X_train shape {xtr.shape}")
        if xa.shape != (5000, 500):
            raise RuntimeError(f"device0{i} X_attack shape {xa.shape}")
        if ptr.shape != (25000,) or pa.shape != (5000,):
            raise RuntimeError(f"device0{i} plaintext shape {ptr.shape}/{pa.shape}")

        hits = [(k, verify_key(ptr, ytr, k)) for k in range(256)]
        key, best = max(hits, key=lambda t: t[1])
        attack_hit = verify_key(pa, ya, key)
        if best != 1.0 or attack_hit != 1.0:
            raise RuntimeError(f"device0{i} 标签复核失败: key={key} train={best} attack={attack_hit}")

        np.savez_compressed(
            OUT / f"device0{i}.npz",
            X_train=xtr, Y_train=ytr, plaintexts_train=ptr,
            X_attack=xa, Y_attack=ya, plaintexts_attack=pa,
            key=np.int64(key),
        )
        audit[f"device0{i}"] = {
            "zip": str(SRC / f"device0{i}_dataset.zip"),
            "zip_bytes": int((SRC / f"device0{i}_dataset.zip").stat().st_size),
            "X_train_shape": list(xtr.shape), "X_attack_shape": list(xa.shape),
            "dtype": str(xtr.dtype), "key": int(key),
            "train_label_match": best, "attack_label_match": attack_hit,
            "mean": float(xtr.mean()), "std": float(xtr.std(ddof=0)),
            "min": float(xtr.min()), "max": float(xtr.max()),
            "p01": float(np.percentile(xtr, 1)), "p99": float(np.percentile(xtr, 99)),
            "train_label_counts": np.bincount(ytr, minlength=9).tolist(),
            "attack_label_counts": np.bincount(ya, minlength=9).tolist(),
            "npz": str(OUT / f"device0{i}.npz"),
            "npz_bytes": int((OUT / f"device0{i}.npz").stat().st_size),
        }
        print(f"device0{i}: key={key} match={best:.6f}/{attack_hit:.6f} "
              f"mean={xtr.mean():.1f} std={xtr.std():.1f} npz={audit[f'device0{i}']['npz_bytes']/1e6:.1f}MB")
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", AUDIT)


if __name__ == "__main__":
    main()
