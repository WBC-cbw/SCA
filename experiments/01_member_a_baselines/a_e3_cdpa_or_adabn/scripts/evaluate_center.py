#!/usr/bin/env python3
"""Center-CMMD 评估：只评 results_center 下的 run，口径与 A-E3 / B-E3 完全一致。

- GE/key rank 复用仓库标准实现 evaluate_ascad.py::ranks（step=100, byte=2）。
- 每个 shift 用自己数据集的 Attack metadata 现算标签 Sbox[pt[2]^key[2]]。
- NTGE 双口径：N_attack（攻击轨迹）与 N_total = N_attack + 45000 条 target_adapt。
- 另读 04_server_overnight/results_oracle/table_oracle_vs_baselines.csv 做对照。
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parents[1]


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


A3 = load_mod(HERE / "scripts/evaluate_a_e3.py", "ev_a3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results_center"))
    ap.add_argument("--tag", default="center",
                    help="run 名里的方法标记：cdpa_<tag>_<shift>_s<seed>")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--step", type=int, default=100)
    ap.add_argument("--out", default=str(HERE / "results_center/eval"))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    EA = A3.load_eval_module()
    results = Path(args.results)
    rows = []

    for shift, dataset in A3.SHIFTS.items():
        with h5py.File(dataset, "r") as h:
            meta = np.asarray(h["Attack_traces/metadata"])
        plaintext = np.asarray(meta["plaintext"])
        key = np.asarray(meta["key"])
        labels = A3.SBOX[np.bitwise_xor(plaintext[:, A3.BYTE],
                                        np.uint8(int(key[0, A3.BYTE])))].astype(np.int64)
        for seed in seeds:
            run = f"cdpa_{args.tag}_{shift}_s{seed}"
            run_dir = results / run
            pred = run_dir / "predictions_attack.npy"
            if not pred.exists():
                print(f"[skip] {run}: no predictions ({pred})", flush=True)
                continue
            probs = np.load(pred)
            assert probs.shape[1] == 256, probs.shape
            curve = EA.ranks(probs, plaintext, key, A3.BYTE, args.step)
            rec = A3.summary_from_curve(curve, adapted=True)
            p = np.clip(probs, 1e-12, 1.0)
            rmeta = A3.read_json(run_dir / "run_meta.json") or {}
            rec.update({
                "shift": shift,
                "method": f"cdpa_{args.tag}_oracle" if seed == 42 else f"cdpa_{args.tag}",
                "run": run,
                "seed": seed,
                "dataset": str(dataset),
                "predictions": str(pred),
                "n_attack_traces": int(len(probs)),
                "step": args.step,
                "target_byte": A3.BYTE,
                "real_key_byte": int(key[0, A3.BYTE]),
                "attack_accuracy": round(float((probs.argmax(1) == labels).mean()), 6),
                "mean_max_softmax": round(float(probs.max(1).mean()), 6),
                "mean_entropy_nats": round(float(-(p * np.log(p)).sum(1).mean()), 6),
                "train_seconds": (rmeta or {}).get("train_seconds"),
                "sec_per_epoch_mean": (rmeta or {}).get("sec_per_epoch_mean"),
                "oracle_class_labels": (rmeta or {}).get("oracle_class_labels"),
                "beta": (rmeta or {}).get("beta"),
            })
            rows.append(rec)
            with (out_root / f"{run}_ge.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["traces", "ge"])
                w.writerows(curve)
            # 与 evaluate_a_e3.py 相同的 per-run JSON，便于复用 plot_a_e3.py 的样式
            sh_dir = out_root / shift
            sh_dir.mkdir(parents=True, exist_ok=True)
            rec_json = dict(rec)
            rec_json["ge_curve"] = [{"traces": int(n), "ge": int(g)} for n, g in curve]
            (sh_dir / f"{run}.json").write_text(
                json.dumps(rec_json, indent=2), encoding="utf-8")
            print(f"[{rec['method']:22s}] {shift:8s} s{seed} NTGE={str(rec['ntge_first']):6s} "
                  f"stable={str(rec['ntge_stable']):6s} GE@10k={str(rec['ge_at_10000']):4s} "
                  f"GE@1k={str(rec['ge_at_1000']):4s} acc={rec['attack_accuracy']:.4f}",
                  flush=True)

    out_root.mkdir(parents=True, exist_ok=True)
    fields = ["shift", "method", "run", "seed", "ntge_first", "ntge_stable",
              "ge_at_1000", "ge_at_2000", "ge_at_5000", "ge_at_10000", "min_ge",
              "final_ge", "n_zero_points", "transient_only", "sr_at_1000",
              "sr_at_10000", "n_attack_at_ge1", "n_total_at_ge1",
              "n_attack_at_stable_ge0", "n_total_at_stable_ge0", "attack_accuracy",
              "mean_max_softmax", "mean_entropy_nats", "train_seconds",
              "sec_per_epoch_mean", "oracle_class_labels", "beta"]
    with (out_root / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})
    (out_root / "eval_all.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} evaluations -> {out_root}", flush=True)

    # 与 8.1.15 的 P-CMMD / oracle 及 base 对照
    ref = Path(HERE).parents[1] / "04_server_overnight/results_oracle/table_oracle_vs_baselines.csv"
    if ref.exists() and rows:
        import statistics as st
        agg = {}
        for r in rows:
            agg.setdefault(r["shift"], []).append(r)
        lines = [("shift", "method", "n", "ntge_first_mean", "ntge_first_sd",
                  "ntge_stable_mean", "stable_rate", "ge10000_mean", "n_total_ge1")]
        with ref.open(encoding="utf-8") as f:
            for x in csv.DictReader(f):
                lines.append((x["shift"], x["method"], "3", x["ntge_first_mean"],
                              x["ntge_first_sd"], x["ntge_stable_mean"],
                              x["stable_rate"], x["ge10000_mean"], x["n_total_ge1"]))
        for shift, rs in agg.items():
            first = [r["ntge_first"] if r["ntge_first"] is not None else 10000 for r in rs]
            stable = [r["ntge_stable"] if r["ntge_stable"] is not None else 10000 for r in rs]
            ge10 = [r["ge_at_10000"] for r in rs]
            lines.append((shift, "center_cmmd_oracle", str(len(rs)),
                          f"{st.mean(first):.1f}",
                          f"{(st.stdev(first) if len(first) > 1 else 0.0):.1f}",
                          f"{st.mean(stable):.1f}",
                          f"{sum(1 for r in rs if r['ntge_stable'] is not None)}/{len(rs)}",
                          f"{st.mean(ge10):.2f}",
                          f"{st.mean([r['n_total_at_ge1'] for r in rs]):.0f}"))
        with (out_root / "table_center_vs_baselines.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerows(lines)
        print(f"wrote {out_root/'table_center_vs_baselines.csv'}", flush=True)


if __name__ == "__main__":
    main()
