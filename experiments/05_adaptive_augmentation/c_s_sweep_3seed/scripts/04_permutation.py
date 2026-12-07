# -*- coding: utf-8 -*-
"""Trajectory-order permutation test for every S-sweep run (10 shuffles each).

For each run: shuffle the 10k attack traces 10 times, recompute first/stable NTGE,
report mean/sd/min/max. Also counts how often a shuffle reaches GE=0 *earlier*
than the original ordering (false-positive rate of the ordering).
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parents[1]
EVAL_SRC = ROOT / "experiments/cdan-sca-diagnosis/scripts/evaluate_ascad.py"
DATA = Path("D:/sca_project/ASCAD_data")
SHIFTS = {"desync50": DATA / "ASCAD_desync50.h5", "desync100": DATA / "ASCAD_desync100.h5"}
ROOTS = [HERE / "results/runs", HERE / "results/runs_s42", HERE / "results/runs_s100"]
BYTE = 2
STEP = 100
N_SHUFFLE = 10
SBOX = np.frombuffer(bytes.fromhex(
    "637c777bf26b6fc53001672bfed7ab76ca82c97dfa5947f0add4a2af9ca472c0"
    "b7fd9326363ff7cc34a5e5f171d8311504c723c31896059a071280e2eb27b275"
    "09832c1a1b6e5aa0523bd6b329e32f8453d100ed20fcb15b6acbbe394a4c58cf"
    "d0efaafb434d338545f9027f503c9fa851a3408f929d38f5bcb6da2110fff3d2"
    "cd0c13ec5f974417c4a77e3d645d197360814fdc222a908846eeb814de5e0bdb"
    "e0323a0a4906245cc2d3ac629195e479e7c8376d8dd54ea96c56f4ea657aae08"
    "ba78252e1ca6b4c6e8dd741f4bbd8b8a703eb5664803f60e613557b986c11d9e"
    "e1f8981169d98e949b1e87e9ce5528df8ca1890dbfe6426841992d0fb054bb16"),
    dtype=np.uint8)


def load_eval():
    spec = importlib.util.spec_from_file_location("eval_ascad", str(EVAL_SRC))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def summarize(curve):
    ge = {n: r for n, r in curve}
    zeros = [n for n, r in curve if r == 0]
    first = zeros[0] if zeros else 10000
    stable = None
    if zeros and curve[-1][1] == 0:
        for n, r in reversed(curve):
            if r == 0:
                stable = n
            else:
                break
    return first, (stable if stable is not None else 10000)


def main():
    EA = load_eval()
    rng = np.random.default_rng(20261207)
    out = []
    for sh, ds in SHIFTS.items():
        with h5py.File(ds, "r") as h:
            meta = np.asarray(h["Attack_traces/metadata"])
        plaintext = np.asarray(meta["plaintext"])
        key = np.asarray(meta["key"])
        for root in ROOTS:
            if not root.exists():
                continue
            for run in sorted(root.glob(f"cdpa_{sh}_s*_aug*w15")):
                pred = run / "predictions_attack.npy"
                if not pred.exists():
                    continue
                probs = np.load(pred)
                curve0 = EA.ranks(probs, plaintext, key, BYTE, STEP)
                first0, stable0 = summarize(curve0)
                firsts, stables = [], []
                for _ in range(N_SHUFFLE):
                    idx = rng.permutation(len(probs))
                    c = EA.ranks(probs[idx], plaintext, key, BYTE, STEP)
                    f, s = summarize(c)
                    firsts.append(f)
                    stables.append(s)
                out.append({
                    "shift": sh, "run": run.name,
                    "orig_first": first0, "orig_stable": stable0,
                    "perm_first_mean": float(np.mean(firsts)), "perm_first_sd": float(np.std(firsts, ddof=1)),
                    "perm_first_min": int(np.min(firsts)), "perm_first_max": int(np.max(firsts)),
                    "perm_stable_mean": float(np.mean(stables)), "perm_stable_sd": float(np.std(stables, ddof=1)),
                    "n_shuffles_earlier_than_orig": int(sum(1 for f in firsts if f < first0)),
                    "shuffles": firsts,
                })
                print(f"{sh:9s} {run.name:36s} orig {first0:5d}/{str(stable0):5s} "
                      f"perm {np.mean(firsts):6.0f}+-{np.std(firsts, ddof=1):5.0f}", flush=True)
    dest = HERE / "results/permutation.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    with (HERE / "results/permutation.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["shift", "run", "orig_first", "orig_stable", "perm_first_mean", "perm_first_sd",
                    "perm_first_min", "perm_first_max", "perm_stable_mean", "shuffles_earlier_than_orig"])
        for r in out:
            w.writerow([r["shift"], r["run"], r["orig_first"], r["orig_stable"], f"{r['perm_first_mean']:.1f}",
                        f"{r['perm_first_sd']:.1f}", r["perm_first_min"], r["perm_first_max"],
                        f"{r['perm_stable_mean']:.1f}", r["n_shuffles_earlier_than_orig"]])
    print("wrote", dest, len(out), "runs")


if __name__ == "__main__":
    main()
