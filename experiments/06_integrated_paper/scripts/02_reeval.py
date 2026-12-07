# -*- coding: utf-8 -*-
"""Unified re-evaluation of every registered run with the frozen evaluator.

Uses experiments/cdan-sca-diagnosis/scripts/evaluate_ascad.py::ranks (byte=2,
step=100) against the matching ASCAD desync dataset. Produces per-run JSON,
a flat summary CSV, GE curves, and a mismatch report against archived evals.
"""
from __future__ import annotations
import csv, hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
DATA = Path("D:/sca_project/ASCAD_data")
CENSOR = 10000

def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

ev = load_mod(ROOT / "experiments/cdan-sca-diagnosis/scripts/evaluate_ascad.py", "eval_ascad")

def stable_ntge(curve):
    """Start of the final run of zeros (None if last point is not 0)."""
    if not curve or curve[-1][1] != 0:
        return None
    a = len(curve) - 1
    while a > 0 and curve[a-1][1] == 0:
        a -= 1
    return curve[a][0]

def at(curve, n):
    d = {t: r for t, r in curve}
    return d.get(n)

def summarize(curve):
    first = next((n for n, r in curve if r == 0), None)
    st = stable_ntge(curve)
    out = dict(ntge_first=first, ntge_stable=st, n_zero=sum(1 for _, r in curve if r == 0),
               min_ge=min(r for _, r in curve), ge_at_1000=at(curve, 1000),
               ge_at_2000=at(curve, 2000), ge_at_5000=at(curve, 5000),
               ge_at_10000=at(curve, 10000))
    out["sr_at_1000"] = int(out["ge_at_1000"] == 0) if out["ge_at_1000"] is not None else None
    out["sr_at_10000"] = int(out["ge_at_10000"] == 0) if out["ge_at_10000"] is not None else None
    return out

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def reported_values(entry):
    rp = entry.get("reported")
    if not rp: return {}
    p = Path(rp)
    if not p.exists(): return {}
    if p.suffix == ".json":
        j = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(j, dict) and "runs" in j:  # server export style
            for r in j["runs"]:
                if r.get("run") == entry["run"]:
                    return dict(ntge_first=r.get("ntge_first"), ntge_stable=r.get("ntge_stable"),
                                ge_at_10000=r.get("ge@10000"), sr_at_10000=int(r.get("ge@10000") == 0),
                                train_seconds=r.get("train_seconds"), n_adapt=r.get("target_adapt"))
            return {}
        d = dict(ntge_first=j.get("ntge_first", j.get("ntge")), ntge_stable=j.get("ntge_stable"),
                 ge_at_10000=j.get("ge_at_10000"), sr_at_10000=j.get("sr_at_10000"),
                 train_seconds=j.get("train_seconds"), n_adapt=j.get("n_adapt"))
        return d
    return {}

def run_meta(entry):
    p = Path(entry["pred"]).parent / "run_meta.json"
    if p.exists():
        try: return json.loads(p.read_text(encoding="utf-8"))
        except Exception: return {}
    return {}

def main():
    reg = json.loads((HERE / "results/registry.json").read_text(encoding="utf-8"))
    outdir = HERE / "results/reeval"; (outdir / "runs").mkdir(parents=True, exist_ok=True)
    cache = {}
    rows, curves, mismatches = [], {}, []
    for i, e in enumerate(reg["runs"], 1):
        sh = e["shift"]
        if sh not in cache:
            import h5py
            with h5py.File(DATA / f"ASCAD_{sh}.h5", "r") as h:
                meta = np.array(h["Attack_traces/metadata"])
                cache[sh] = (np.asarray(meta["plaintext"]), np.asarray(meta["key"]))
        pt, key = cache[sh]
        probs = np.load(e["pred"])
        if probs.shape[1] != 256:
            raise SystemExit(f"bad shape {e['run']} {probs.shape}")
        curve = ev.ranks(probs, pt, key, 2, 100)
        s = summarize(curve)
        rep = reported_values(e)
        diffs = {}
        for k in ("ntge_first", "ntge_stable", "ge_at_10000"):
            if rep.get(k) is not None and s.get(k) != rep.get(k):
                diffs[k] = [s.get(k), rep.get(k)]
        if rep.get("sr_at_10000") is not None and s.get("sr_at_10000") != rep.get("sr_at_10000"):
            diffs["sr_at_10000"] = [s.get("sr_at_10000"), rep.get("sr_at_10000")]
        if diffs:
            mismatches.append(dict(run=e["run"], reported=str(e.get("reported")), diffs=diffs))
        rm = run_meta(e)
        ts = rep.get("train_seconds") or rm.get("train_seconds")
        row = dict(method=e["method"], label=e["label"], shift=sh, seed=e["seed"], run=e["run"],
                   n_adapt=e["n_adapt"], ntge_first=s["ntge_first"], ntge_stable=s["ntge_stable"],
                   stable=int(s["ntge_stable"] is not None), n_zero=s["n_zero"], min_ge=s["min_ge"],
                   ge_at_1000=s["ge_at_1000"], ge_at_2000=s["ge_at_2000"], ge_at_5000=s["ge_at_5000"],
                   ge_at_10000=s["ge_at_10000"], sr_at_1000=s["sr_at_1000"], sr_at_10000=s["sr_at_10000"],
                   n_attack=10000, n_total=(s["ntge_stable"] + e["n_adapt"]) if s["ntge_stable"] is not None else None,
                   train_seconds=ts, pred_sha256=sha256(e["pred"]), pred_path=e["pred"],
                   reported=str(e.get("reported") or ""), exp_dir=e["exp_dir"], role=e["role"],
                   status="ok", note=e.get("note", ""))
        rows.append(row)
        (outdir / "runs" / f"{e['run']}.json").write_text(json.dumps(dict(
            **row, ge_curve=[dict(traces=t, ge=r) for t, r in curve]), indent=1), encoding="utf-8")
        curves[e["run"]] = [[t, r] for t, r in curve]
        if i % 10 == 0: print(i, e["run"], s["ntge_first"], s["ntge_stable"], flush=True)
    with (outdir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (outdir / "curves.json").write_text(json.dumps(curves), encoding="utf-8")
    (outdir / "mismatches.json").write_text(json.dumps(dict(n=len(mismatches), items=mismatches), indent=1), encoding="utf-8")
    print("runs", len(rows), "mismatches", len(mismatches))
    for m in mismatches[:20]: print(m)

if __name__ == "__main__":
    main()
