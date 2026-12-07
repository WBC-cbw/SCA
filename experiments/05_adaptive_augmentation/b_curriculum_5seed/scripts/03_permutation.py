# -*- coding: utf-8 -*-
"""Trajectory-order permutation check (10x) for every curriculum run that reaches GE=0."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EVAL_SRC = ROOT / "experiments/cdan-sca-diagnosis/scripts/evaluate_ascad.py"
DATA = Path("D:/sca_project/ASCAD_data")
SHIFTS = {"desync50": DATA / "ASCAD_desync50.h5", "desync100": DATA / "ASCAD_desync100.h5"}
N_PERM = 10


def load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_ascad", str(EVAL_SRC))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    EA = load_eval_module()
    out = {"n_perm": N_PERM, "step": 100, "runs": []}
    for shift, path in SHIFTS.items():
        with h5py.File(path, "r") as h:
            meta = np.asarray(h["Attack_traces/metadata"])
        pt = np.asarray(meta["plaintext"]); key = np.asarray(meta["key"])
        for p in sorted((HERE / "results/runs").glob(f"cdpa_{shift}_*_aug250cur")):
            pred = p / "predictions_attack.npy"
            if not pred.exists():
                continue
            probs = np.load(pred)
            base = EA.ranks(probs, pt, key, 2, 100)
            zeros = [n for n, r in base if r == 0]
            run = p.name
            if not zeros:
                out["runs"].append({"run": run, "shift": shift, "ntge_original": None,
                                    "note": "no GE=0 in 10k, permutation skipped"})
                continue
            ntges = []
            rng = np.random.default_rng(int(run.split("_s")[1][:2]) + 7000)
            for _ in range(N_PERM):
                perm = rng.permutation(len(probs))
                c = EA.ranks(probs[perm], pt[perm], key, 2, 100)
                z = [n for n, r in c if r == 0]
                ntges.append(z[0] if z else 10000)
            rec = {"run": run, "shift": shift, "ntge_original": zeros[0],
                   "perm_ntge": ntges, "perm_mean": float(np.mean(ntges)),
                   "perm_std": float(np.std(ntges, ddof=1)),
                   "perm_min": int(np.min(ntges)), "perm_max": int(np.max(ntges))}
            out["runs"].append(rec)
            print(run, rec["ntge_original"], "->", round(rec["perm_mean"]), "+-", round(rec["perm_std"]), flush=True)
    dest = HERE / "results/permutation.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", dest)


if __name__ == "__main__":
    main()
