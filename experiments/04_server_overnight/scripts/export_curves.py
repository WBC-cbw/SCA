#!/usr/bin/env python3
"""Export GE curves + metrics for the overnight server runs (DANN audit + P-CMMD).

Same conventions as summarize_overnight.py / evaluate_ascad.py:
  ranks(probs, plaintext, key, byte=2, step=100), NTGE censored at 10000.

Writes ONE json: {runs:[{run,shift,arm,seed,group,meta,curve:[[t,rank],...],...}]}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHIFT_FILES = {
    "desync50": "D:/sca_project/ASCAD_data/ASCAD_desync50.h5",
    "desync100": "D:/sca_project/ASCAD_data/ASCAD_desync100.h5",
}
CENSOR = 10000


def load_mod(name, rel):
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location(name, str(ROOT / rel))
    m = module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def attack_labels(shift):
    sbox = load_mod("e0", "experiments/00_common_e0/scripts/train_e0_torch.py").AES_Sbox
    with h5py.File(SHIFT_FILES[shift], "r") as f:
        meta = np.asarray(f["Attack_traces/metadata"])
        key = np.asarray(f["Profiling_traces/metadata"]["key"])
    pt = np.asarray(meta["plaintext"])
    kb = int(key[0, 2])
    return sbox[np.bitwise_xor(pt[:, 2], kb)].astype(np.int64), pt, key


def lookup(curve, k):
    for t, r in curve:
        if int(t) == k:
            return int(r)
    return None


def arm_of(name, meta, group):
    if group == "aug":
        return "cdpa_aug"
    if group == "a4_oracle":
        return "p_cmmd_oracle"
    if group == "a4":
        return "p_cmmd"
    v = meta.get("variants") or []
    if group == "a2b":
        return "dann_" + (v[0].lower() if v else "ttur")
    return "dann_" + (v[0].lower() if v else "base")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--roots", nargs="+", required=True,
                    help="dir:group pairs, e.g. runs/a4:a4 runs/a2b_v2:a2b_v2")
    ap.add_argument("--only-variant", default="",
                    help="optional, e.g. B -> keep only runs whose variants == ['B']")
    args = ap.parse_args()
    ranks = load_mod("ev", "experiments/cdan-sca-diagnosis/scripts/evaluate_ascad.py").ranks
    rows = []
    for spec in args.roots:
        root, group = spec.split(":")
        for d in sorted(Path(root).iterdir()):
            if not d.is_dir():
                continue
            meta_p, pred_p = d / "run_meta.json", d / "predictions_attack.npy"
            if not meta_p.exists() or not pred_p.exists():
                print("skip", d.name, flush=True)
                continue
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if args.only_variant and meta.get("variants") != [args.only_variant]:
                continue
            shift = meta.get("shift")
            if shift not in SHIFT_FILES:
                print("skip-no-shift", d.name, flush=True)
                continue
            probs = np.load(pred_p)
            y, pt, key = attack_labels(shift)
            curve = [[int(t), int(r)] for t, r in ranks(probs, pt, key, 2, step=100)]
            zero = [t for t, r in curve if r == 0]
            stable = None
            for t, r in curve:
                if all(rr == 0 for tt, rr in curve if tt >= t):
                    stable = int(t)
                    break
            rec = {
                "run": d.name, "group": group, "arm": arm_of(d.name, meta, group),
                "shift": shift, "seed": meta.get("seed"), "variants": meta.get("variants"),
                "beta": meta.get("beta"), "tau": meta.get("tau"),
                "proto_layer": meta.get("proto_layer"),
                "target_adapt": meta.get("target_adapt"),
                "train_seconds": meta.get("train_seconds"),
                "attack_acc": float((probs.argmax(1) == y).mean()),
                "n_attack_rows": int(probs.shape[0]),
                "ntge_first": int(zero[0]) if zero else CENSOR,
                "ntge_stable": stable if stable is not None else CENSOR,
                "min_ge": int(min(r for _, r in curve)),
                "ge@100": lookup(curve, 100), "ge@1000": lookup(curve, 1000),
                "ge@2000": lookup(curve, 2000), "ge@5000": lookup(curve, 5000),
                "ge@10000": lookup(curve, 10000),
                "curve": curve,
            }
            rec["n_total_ge1"] = (rec["ntge_first"] + int(meta.get("target_adapt") or 0)
                                  if rec["ntge_first"] < CENSOR else None)
            rows.append(rec)
            print(f"{rec['run']:38s} {rec['arm']:10s} ntge={rec['ntge_first']:5d} "
                  f"ge@10k={rec['ge@10000']}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"runs": rows, "censor": CENSOR}, indent=1), encoding="utf-8")
    print(f"[export] {len(rows)} runs -> {args.out}")


if __name__ == "__main__":
    main()
