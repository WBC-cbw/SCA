#!/usr/bin/env python3
"""A-E4：GE 伪影控制（常量 HW 先验/常量类/明文置换/轨迹置换）与先验校正。

标准 GE 在 9 类 HW 标签下有一个天然风险：常量分类器或 HW 先验也能在有限
样本上偶然把真实 key 排到前面。本脚本为每个 run 计算：
  - 标准 GE 与先验校正 GE（减去 source_train 的 HW 先验）
  - 常量 HW 先验模型、9 个常量 one-hot 类
  - 10 次明文置换零分布（破坏 trace-key 对齐）
  - 10 次轨迹置换零分布（破坏 prediction-trace 对齐）
并记录预测-真实 HW 的 Spearman 相关与混淆矩阵。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from xmega_common import (HERE, first_ntge, ge_curve, load_protocol,
                          stable_ntge)

METHODS = ["source_only", "cdpa_mmd", "aug_only", "aug_mmd", "dann", "cdan_sca"]
N_PERM = 10
RNG = np.random.default_rng(20261208)


def rankdata(a):
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = np.arange(len(a), dtype=np.float64)
    # average ties
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i + 1
        while j < len(a) and sorted_a[j] == sorted_a[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = (i + j - 1) / 2.0
        i = j
    return ranks


def spearman(a, b):
    ra, rb = rankdata(np.asarray(a)), rankdata(np.asarray(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0


def summarize(curve):
    return {"first": first_ntge(curve), "stable": stable_ntge(curve),
            "ge5k": curve[-1][1] if curve else None}


def main():
    src = load_protocol("device01")
    prior = np.bincount(src["source_train_y"], minlength=9).astype(np.float64)
    prior /= prior.sum()
    rows, per_run = [], {}
    const_rows = []

    # 常量模型基线（与 run 无关，只依赖目标设备/标签顺序）
    for target in ["device02", "device04"]:
        d = load_protocol(target)
        pt, key = d["target_attack_plaintext"], d["target_key"]
        n = len(pt)
        for c in range(9):
            probs = np.zeros((n, 9), dtype=np.float32); probs[:, c] = 1.0
            s = summarize(ge_curve(probs, pt, key))
            s.update({"target": target, "model": f"const_class_{c}"})
            const_rows.append(s)
        pconst = np.tile(prior.astype(np.float32), (n, 1))
        s = summarize(ge_curve(pconst, pt, key))
        s.update({"target": target, "model": "source_train_hw_prior"})
        const_rows.append(s)
        s = summarize(ge_curve(pconst, pt, key, prior=prior))
        s.update({"target": target, "model": "source_train_hw_prior_corrected"})
        const_rows.append(s)

    for run_dir in sorted((HERE / "results/runs").iterdir()):
        pred = run_dir / "predictions_attack.npy"
        evf = run_dir / "eval.json"
        if not pred.exists() or not evf.exists():
            continue
        ev = json.loads(evf.read_text(encoding="utf-8"))
        method, target, seed = ev["method"], ev["target_device"], int(ev["seed"])
        d = load_protocol(target)
        pt, key, y = d["target_attack_plaintext"], d["target_key"], d["target_attack_y"]
        probs = np.load(pred).astype(np.float64)
        n = len(pt)
        std = summarize(ge_curve(probs, pt, key))
        corr = summarize(ge_curve(probs, pt, key, prior=prior))
        pred_cls = probs.argmax(1)
        cm = np.zeros((9, 9), dtype=int)
        for t, p in zip(y, pred_cls):
            cm[int(t), int(p)] += 1

        # 明文置换：破坏 trace 与 key/plaintext 的对应
        null_first, null_stable = [], []
        for _ in range(N_PERM):
            perm = RNG.permutation(n)
            c = ge_curve(probs, pt[perm], key)
            s = summarize(c)
            null_first.append(s["first"]); null_stable.append(s["stable"])
        # 轨迹置换：破坏 prediction 与 trace 的对应（常量模型完全不变）
        trace_first, trace_stable = [], []
        for _ in range(N_PERM):
            perm = RNG.permutation(n)
            c = ge_curve(probs[perm], pt, key)
            s = summarize(c)
            trace_first.append(s["first"]); trace_stable.append(s["stable"])

        def pval(obs, null):
            if obs is None:
                return None
            vals = [x for x in null if x is not None and x <= obs]
            return (1 + len(vals)) / (1 + len(null))

        rec = {
            "run": run_dir.name, "method": method, "target": target, "seed": seed,
            "accuracy": float((pred_cls == y).mean()),
            "spearman_pred_hw": spearman(pred_cls, y),
            "pred_counts": np.bincount(pred_cls, minlength=9).tolist(),
            "unique_pred_classes": int(len(np.unique(pred_cls))),
            "std": std, "corrected": corr,
            "std_p_first": pval(std["first"], null_first),
            "std_p_stable": pval(std["stable"], null_stable),
            "null_first": null_first, "null_stable": null_stable,
            "trace_first": trace_first, "trace_stable": trace_stable,
            "null_stable_count": int(sum(x is not None for x in null_stable)),
            "trace_stable_count": int(sum(x is not None for x in trace_stable)),
            "confusion": cm.tolist(),
        }
        per_run[run_dir.name] = rec
        rows.append({
            "run": run_dir.name, "method": method, "target": target, "seed": seed,
            "accuracy": round(rec["accuracy"], 4),
            "spearman": round(rec["spearman_pred_hw"], 3),
            "std_first": std["first"], "std_stable": std["stable"], "std_ge5k": std["ge5k"],
            "corr_first": corr["first"], "corr_stable": corr["stable"], "corr_ge5k": corr["ge5k"],
            "null_stable_count": rec["null_stable_count"],
            "trace_stable_count": rec["trace_stable_count"],
        })
        print(run_dir.name, "acc", round(rec["accuracy"], 4),
              "rho", round(rec["spearman_pred_hw"], 3),
              "std", std["first"], std["stable"], "corr", corr["first"], corr["stable"],
              "null_stable", rec["null_stable_count"], flush=True)

    (HERE / "results/controls.json").write_text(
        json.dumps({"per_run": per_run, "constant_baselines": const_rows,
                    "n_perm": N_PERM, "rng_seed": 20261208,
                    "source_hw_prior": prior.tolist()}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    with open(HERE / "results/table_controls.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(HERE / "results/table_constant_baselines.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["target", "model", "first", "stable", "ge5k"])
        w.writeheader(); w.writerows(const_rows)
    print("wrote results/controls.json, table_controls.csv, table_constant_baselines.csv")


if __name__ == "__main__":
    main()
