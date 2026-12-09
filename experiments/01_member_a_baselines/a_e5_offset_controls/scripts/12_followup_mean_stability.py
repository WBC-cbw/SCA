#!/usr/bin/env python3
"""A-E5 follow-up: 240 repeated 1-trace global-mean controls (device05-08).

For each target x source seed, draw 20 independent target_adapt traces and use
the trace-wide scalar mean as the only target statistic.  No target labels, no
target_attack values and no GE-based selection enter mu.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
A5 = HERE.parent
A4 = A5.parent / "a_e4_real_device"
sys.path.insert(0, str(A4 / "scripts"))
from xmega_common import (ROOT, XMEGACNN, calibration_stats, first_ntge,  # noqa: E402
                          ge_curve, load_device, predict_probs, stable_ntge)

TARGETS = ("device05", "device06", "device07", "device08")
SEEDS = (42, 43, 44)
DRAWS = 20
CENSOR = 5000


def sampling_seed(target: str, source_seed: int) -> int:
    """Deterministic seed; depends only on target id and source seed."""
    return 500000 + int(source_seed) * 100 + int(target[-2:]) * 1000


def estimate_mu(adapt: np.ndarray, adapt_index: int) -> float:
    """One global scalar: all 500 samples of one target_adapt trace."""
    return float(adapt[int(adapt_index)].mean())


def sample_indices(target: str, source_seed: int, draws: int = DRAWS) -> np.ndarray:
    rng = np.random.default_rng(sampling_seed(target, source_seed))
    return rng.integers(0, len(load_device(target)["X_train"]), size=int(draws))


def stats_curve(probs: np.ndarray, y: np.ndarray, pt: np.ndarray, key: int) -> dict:
    curve = ge_curve(probs, pt, key, step=1)
    first = first_ntge(curve)
    stable = stable_ntge(curve)
    ge = {q: next((g for t, g in curve if t == q), None)
          for q in (1, 5, 10, 20, 50, 100, 5000)}
    cal = calibration_stats(probs, y)
    return {
        "ntge_first": first,
        "ntge_stable": stable,
        "stable_reached": stable is not None,
        "ge1": ge[1], "ge5": ge[5], "ge10": ge[10], "ge20": ge[20],
        "ge50": ge[50], "ge100": ge[100], "ge5000": ge[5000],
        "n_total_stable": (stable if stable is not None else CENSOR) + 1,
        "accuracy": cal["accuracy"],
        "ece_15bin": cal["ece_15bin"],
        "top1_share": cal["top1_share"],
        "confident_wrong_ge_0.9": cal["confident_wrong_ge_0.9"],
        "mean_entropy_nats": cal["mean_entropy_nats"],
        "mean_max_softmax": cal["mean_max_softmax"],
        "unique_pred_classes": cal["unique_pred_classes"],
    }


def create_model(source_seed: int, device: str):
    model = XMEGACNN(num_classes=9).to(device)
    ckpt = ROOT / "outputs/models/a_e4" / f"source_s{source_seed}" / "ckpt.pt"
    state = torch.load(str(ckpt), map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def infer_with_mu(model, x_attack: np.ndarray, mu: float, source_std: float,
                  device: str) -> np.ndarray:
    # Audited A-E4/A-E5 data flow: scalar mu, source std, no target labels.
    x = ((x_attack - mu) / source_std)[:, None, :]
    return predict_probs(model, x, device=device)


def to_jsonable(value):
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fields})


def load_baselines() -> tuple[dict, dict]:
    controls = {}
    cpath = A5 / "results/new_device_controls.csv"
    with cpath.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["target"], int(row["seed"]), row["method"])
            controls[key] = row
    mmd = {}
    mpath = A5 / "results/c1_mmd_step1.csv"
    with mpath.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mmd[(row["target"], int(row["seed"]))] = row
    return controls, mmd


def fnum(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def summary_rows(records: list[dict], controls: dict, mmd: dict,
                 targets: list[str], seeds: list[int]) -> list[dict]:
    rows = []
    for target in targets:
        for seed in seeds:
            rs = [r for r in records if r["target"] == target and r["source_seed"] == seed]
            assert len(rs) == DRAWS, (target, seed, len(rs))
            vals = [r["n_total_stable"] - 1 for r in rs]  # censor at 5000
            stable = [v for v in vals if v < CENSOR]
            src = controls.get((target, seed, "source_only"), {})
            m10 = controls.get((target, seed, "mean_scalar_n10"), {})
            m100 = controls.get((target, seed, "mean_scalar_n100"), {})
            m25k = controls.get((target, seed, "mean_scalar_n25000"), {})
            mm = mmd.get((target, seed), {})
            rows.append({
                "target": target,
                "source_seed": seed,
                "n_draws": len(rs),
                "mean": round(statistics.mean(vals), 3),
                "median": round(statistics.median(vals), 3),
                "std": round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0,
                "min": min(vals),
                "max": max(vals),
                "stable_count": len(stable),
                "stable_rate": round(len(stable) / len(vals), 3),
                "censored_count": len(vals) - len(stable),
                "mean_accuracy": round(statistics.mean([r["accuracy"] for r in rs]), 6),
                "mean_ece_15bin": round(statistics.mean([r["ece_15bin"] for r in rs]), 6),
                "mean_top1_share": round(statistics.mean([r["top1_share"] for r in rs]), 6),
                "source_only_stable": fnum(src.get("ntge_stable_step1")),
                "source_only_ge5000": fnum(src.get("ge5000")),
                "mean10_stable": fnum(m10.get("ntge_stable_step1")),
                "mean100_stable": fnum(m100.get("ntge_stable_step1")),
                "mean25000_stable": fnum(m25k.get("ntge_stable_step1")),
                "mmd_stable": fnum(mm.get("ntge_stable_step1")),
                "mmd_first": fnum(mm.get("ntge_first_step1")),
                "mmd_accuracy": fnum(mm.get("accuracy")),
                "mmd_ece_15bin": fnum(mm.get("ece_15bin")),
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--out-dir", default=str(A5 / "results/followup"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true", help="only assert plumbing, no full matrix")
    args = ap.parse_args()

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.draws != DRAWS:
        raise SystemExit("the archived protocol requires exactly 20 draws")

    # Load all devices first: sampling must not depend on attack content.
    data = {t: load_device(t) for t in targets}
    src = load_device("device01")
    source_std = float(src["X_train"][:20000].std())

    records = []
    for target in targets:
        d = data[target]
        adapt = d["X_train"].astype(np.float32)
        x_attack = d["X_attack"].astype(np.float32)
        y_attack = d["Y_attack"].astype(np.int64)
        plaintexts = d["plaintexts_attack"].reshape(-1).astype(np.uint8)
        key = int(d["key"])
        for source_seed in seeds:
            model = create_model(source_seed, args.device)
            idxs = sample_indices(target, source_seed, args.draws)
            assert len(idxs) == args.draws
            for draw, idx in enumerate(idxs):
                mu = estimate_mu(adapt, int(idx))
                probs = infer_with_mu(model, x_attack, mu, source_std, args.device)
                m = stats_curve(probs, y_attack, plaintexts, key)
                record = {
                    "target": target,
                    "source_seed": source_seed,
                    "draw": draw,
                    "sampling_seed": sampling_seed(target, source_seed),
                    "adapt_index": int(idx),
                    "mu": mu,
                    "n_target_unlabeled": 1,
                    **m,
                }
                records.append({k: to_jsonable(v) for k, v in record.items()})
                print(f"{target} s{source_seed} draw={draw:02d} idx={int(idx)} "
                      f"stable={m['ntge_stable']} acc={m['accuracy']:.4f}", flush=True)

    assert len(records) == len(targets) * len(seeds) * args.draws
    keys = {(r["target"], r["source_seed"], r["draw"]) for r in records}
    assert len(keys) == len(records), "duplicate target/seed/draw records"
    for target in targets:
        for seed in seeds:
            assert len([r for r in records if r["target"] == target and r["source_seed"] == seed]) == args.draws
    assert all(isinstance(r["mu"], float) for r in records)

    controls, mmd = load_baselines()
    summary = summary_rows(records, controls, mmd, targets, seeds)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fields = [
        "target", "source_seed", "draw", "sampling_seed", "adapt_index", "mu",
        "n_target_unlabeled", "ntge_first", "ntge_stable", "stable_reached",
        "ge1", "ge5", "ge10", "ge20", "ge50", "ge100", "ge5000",
        "n_total_stable", "accuracy", "ece_15bin", "top1_share",
        "confident_wrong_ge_0.9", "mean_entropy_nats", "mean_max_softmax",
        "unique_pred_classes",
    ]
    ext_csv = out_dir / "xmega_mean_stability_extended.csv"
    ext_json = out_dir / "xmega_mean_stability_extended.json"
    summary_csv = out_dir / "xmega_mean_stability_summary.csv"
    write_csv(ext_csv, records, fields)
    summary_fields = list(summary[0].keys())
    write_csv(summary_csv, summary, summary_fields)

    per_target = []
    for target in targets:
        rs = [r for r in records if r["target"] == target]
        vals = [r["n_total_stable"] - 1 for r in rs]
        per_target.append({
            "target": target,
            "n_draws": len(rs),
            "mean": round(statistics.mean(vals), 3),
            "median": round(statistics.median(vals), 3),
            "std": round(statistics.stdev(vals), 3),
            "min": min(vals),
            "max": max(vals),
            "stable_count": sum(1 for r in rs if r["stable_reached"]),
            "stable_rate": round(sum(1 for r in rs if r["stable_reached"]) / len(rs), 3),
        })
    payload = {
        "experiment": "A-E5 follow-up: 1-trace global-mean stability (device05-08)",
        "protocol": {
            "targets": targets,
            "seeds": seeds,
            "draws_per_seed": args.draws,
            "total_records": len(records),
            "mu": "float(target_adapt_X[adapt_index].mean())",
            "apply": "((target_attack_X - mu) / source_std)[:,None,:]",
            "n_target_unlabeled": 1,
            "censor": CENSOR,
            "sampling_seed_formula": "500000 + source_seed*100 + target_id*1000",
            "sampling": "numpy default_rng; with replacement",
            "training_runs": 0,
        },
        "files": {"extended_csv": str(ext_csv), "summary_csv": str(summary_csv)},
        "summary_by_target_seed": summary,
        "summary_by_target": per_target,
        "records": records,
    }
    ext_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {ext_csv} ({len(records)} rows)")
    print(f"wrote {summary_csv} ({len(summary)} rows)")
    print(f"wrote {ext_json}")
    print(json.dumps(per_target, indent=2, ensure_ascii=False))
    print("sha256 extended csv", hashlib.sha256(ext_csv.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
