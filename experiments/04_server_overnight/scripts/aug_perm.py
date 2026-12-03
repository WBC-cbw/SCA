#!/usr/bin/env python3
"""Order-permutation robustness check for the shift-augmented runs (10 shuffles).

Protocol matches the earlier B-E3 / C-E4 checks: shuffle the ATTACK TRACE ORDER
(never the labels), recompute the GE curve at step 100, report the first and the
stable GE=0 point of every shuffle. A GE=0 that only shows up in the natural
order is an ordering artefact and must not be quoted as NTGE.

usage: python aug_perm.py --root work/runs/a5_aug --out work/runs/a5_aug/permutation_aug.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

REPO = Path("/data/ai4sci4/uda_sca_2026/repo")
DATA = Path("/data/ai4sci4/uda_sca_2026/data")
CENSOR = 10000
N_PERM = 10


def ranks(probs, pt, key, byte=2, step=100):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ev", str(REPO / "experiments/cdan-sca-diagnosis/scripts/evaluate_ascad.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.ranks(probs, pt, key, byte, step=step)


def stable_point(curve):
    for t, r in curve:
        if all(rr == 0 for tt, rr in curve if tt >= t):
            return int(t)
    return CENSOR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    args = ap.parse_args()

    rng = np.random.default_rng(20261128)
    out = {}
    for d in sorted(Path(args.root).iterdir()):
        pred = d / "predictions_attack.npy"
        if not pred.exists():
            continue
        shift = "desync50" if "desync50" in d.name else "desync100"
        with h5py.File(DATA / f"ASCAD_{shift}.h5", "r") as f:
            meta = np.asarray(f["Attack_traces/metadata"])
            pt = np.asarray(meta["plaintext"])
            key = np.asarray(meta["key"])
        probs = np.load(pred)
        base = ranks(probs, pt, key)
        zeros = [t for t, r in base if r == 0]
        if not zeros:
            out[d.name] = {"shift": shift, "original_first": None, "original_stable": None,
                           "note": "no GE=0 in natural order, permutation skipped"}
            print("skip", d.name, flush=True)
            continue
        firsts, stables = [], []
        for _ in range(args.n_perm):
            idx = rng.permutation(len(probs))
            c = ranks(probs[idx], pt[idx], key)
            z = [t for t, r in c if r == 0]
            firsts.append(int(z[0]) if z else CENSOR)
            stables.append(stable_point(c))
        out[d.name] = {
            "shift": shift,
            "original_first": int(zeros[0]),
            "original_stable": stable_point(base),
            "n_perm": args.n_perm,
            "perm_first": firsts,
            "perm_stable": stables,
            "perm_first_median": float(np.median(firsts)),
            "perm_stable_median": float(np.median(stables)),
            "frac_perm_reach_zero": float(np.mean([f < CENSOR for f in firsts])),
        }
        print(d.name, out[d.name]["original_first"], out[d.name]["original_stable"],
              "->", out[d.name]["perm_first_median"], out[d.name]["perm_stable_median"], flush=True)

    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("[perm] ->", args.out)


if __name__ == "__main__":
    main()
