#!/usr/bin/env python3
"""2x2 增广 x MMD: 复用既有预测 + 6 个仅增广 run。

单元:
  MMD only      = CDPA-MMD (A-E3, 3 seeds)
  aug only      = <shift>_s<seed>_aug100w15_nommd (lambda_mmd=0, 3 seeds)
  aug + MMD     = CDPA-MMD + shift aug S=100 (A-5, 3 seeds)
  neither       = Source Only (B-E2, 3 seeds)
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
EVAL_SRC = ROOT / "experiments/cdan-sca-diagnosis/scripts/evaluate_ascad.py"
H5 = Path("D:/sca_project/ASCAD_data")
SHIFTS = {"desync50": H5 / "ASCAD_desync50.h5", "desync100": H5 / "ASCAD_desync100.h5"}
SEEDS = [42, 43, 44]
N_ADAPT = 45000
CENSOR = 10000.

SBOX_TABLE = np.array([
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16,
], dtype=np.uint8)


def load_eval():
    spec = importlib.util.spec_from_file_location("eval_ascad", str(EVAL_SRC))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def summarize(curve):
    ge_at = {n: r for n, r in curve}
    zeros = [n for n, r in curve if r == 0]
    first = zeros[0] if zeros else None
    stable = None
    if zeros and curve[-1][1] == 0:
        for n, r in reversed(curve):
            if r == 0:
                stable = n
            else:
                break
    return dict(ntge_first=first, ntge_stable=stable,
                ge_at_1000=ge_at.get(1000), ge_at_10000=ge_at.get(10000),
                final_ge=int(curve[-1][1]))


CELLS = [
    ("neither", "Source Only", "source_only"),
    ("mmd_only", "CDPA-MMD (MMD only)", "cdpa_mmd"),
    ("aug_only", "Aug only (no MMD)", "aug_only"),
    ("aug_mmd", "CDPA-MMD + shift aug", "aug_mmd"),
]


def pred_path(method, shift, seed):
    if method == "source_only":
        return ROOT / f"experiments/02_member_b_method/b_e2_architecture_shift/results/predictions/{shift}/cnn_s{seed}.npy"
    if method == "cdpa_mmd":
        return ROOT / f"experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/results/cdpa_{shift}_s{seed}/predictions_attack.npy"
    if method == "aug_mmd":
        return HERE / "results" / "server_a5" / f"cdpa_{shift}_s{seed}_aug100w15" / "predictions_attack.npy"
    if method == "aug_only":
        return HERE / f"results/server_aug_nommd/cdpa_{shift}_s{seed}_aug100w15_nommd/predictions_attack.npy"
    raise ValueError(method)


def main():
    EA = load_eval()
    rows = []
    for shift, h5 in SHIFTS.items():
        with h5py.File(h5, "r") as h:
            meta = np.asarray(h["Attack_traces/metadata"])
        pt = np.asarray(meta["plaintext"]); key = np.asarray(meta["key"])
        key_byte = int(key[0, 2])
        label = SBOX_TABLE[np.bitwise_xor(pt[:, 2], np.uint8(key_byte))].astype(np.int64)
        for cell, label_cell, method in CELLS:
            for seed in SEEDS:
                p = pred_path(method, shift, seed)
                if not p.exists():
                    print(f"[missing] {shift} {cell} s{seed}: {p}")
                    continue
                probs = np.load(p)
                curve = EA.ranks(probs, pt, key, 2, 100)
                rec = summarize(curve)
                rec.update(dict(shift=shift, cell=cell, label=label_cell, seed=seed,
                                n_adapt=N_ADAPT if cell != "neither" else 0,
                                ntge_stable_censored=(rec["ntge_stable"] if rec["ntge_stable"] is not None else CENSOR),
                                ntge_first_censored=(rec["ntge_first"] if rec["ntge_first"] is not None else CENSOR)))
                rows.append(rec)
    out = HERE / "results"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "aug_2x2_raw.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    summary = {}
    for shift in SHIFTS:
        summary[shift] = {}
        for cell, label_cell, _ in CELLS:
            v = [r["ntge_stable_censored"] for r in rows if r["shift"] == shift and r["cell"] == cell]
            fv = [r["ntge_first_censored"] for r in rows if r["shift"] == shift and r["cell"] == cell]
            if not v:
                continue
            summary[shift][cell] = dict(label=label_cell, n=len(v),
                                        stable_mean=float(np.mean(v)), stable_sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                                        first_mean=float(np.mean(fv)),
                                        stable_reached=int(sum(1 for r in rows if r["shift"] == shift and r["cell"] == cell and r["ntge_stable"] is not None and r["ntge_stable"] < CENSOR)))
            print(shift, cell, summary[shift][cell])
    (out / "aug_2x2_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
