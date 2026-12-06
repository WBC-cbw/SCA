# -*- coding: utf-8 -*-
"""Estimate the augmentation magnitude S from the shift-sensitivity curve.

Rules are fixed before any training run (see README 8.1.4):
  R1 (task default): smallest s whose source_val accuracy drops to 50% of the
     peak, or to near-chance; S_est = 2*s.
  R2 (single allowed iteration): s* = argmax_s mean CE(s) over seeds and both
     shift directions; S_est = 2*s*.
  R2b (sensitivity check, no extra training): smallest s whose mean key rank
     recovers 95% of the distance from rank(0) to the random-guess rank 128.5;
     S_est = 2*s.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CURVE = HERE / "results" / "sensitivity_curve_full.json"
OUT = HERE / "results" / "estimates.json"

RANDOM_RANK = 128.5  # expected key rank under a uniform 256-class guess

def main():
    d = json.loads(CURVE.read_text(encoding="utf-8"))
    s_vals = [int(s) for s in d["meta"]["s_values"]]
    seeds = list(d["results"].keys())
    dirs = ["1", "-1"]

    def mean_metric(metric, s, keys=("acc", "ce", "rank")):
        vals = []
        for seed in seeds:
            for dd in dirs:
                vals.append(d["results"][seed]["dirs"][dd][str(s)][metric])
        return sum(vals) / len(vals)

    acc = {s: mean_metric("acc", s) for s in s_vals}
    ce = {s: mean_metric("ce", s) for s in s_vals}
    rank = {s: mean_metric("rank", s) for s in s_vals}
    peak_acc = acc[0]
    half = 0.5 * peak_acc

    r1_hit = [s for s in s_vals if s > 0 and acc[s] <= half]
    r1 = dict(s_star=(r1_hit[0] if r1_hit else None),
              S_est=(2 * r1_hit[0] if r1_hit else None),
              note=("source_val acc 峰值仅 %.3f%%，50%% 阈值 %.3f%% 低于逐点噪声，"
                    "曲线在 s=250 仍未稳定低于阈值 → 规则不可辨识"
                    % (peak_acc * 100, half * 100)) if not r1_hit else "ok")

    ce_peak_s = max(s_vals[1:], key=lambda s: ce[s])
    r2 = dict(s_star=ce_peak_s, S_est=2 * ce_peak_s,
              note="CE 在 s*=%d 处达到峰值（平移后模型最不确定），安全系数 x2" % ce_peak_s)

    target = rank[0] + 0.95 * (RANDOM_RANK - rank[0])
    sat = [s for s in s_vals if s > 0 and rank[s] >= target]
    r2b = dict(s_star=(sat[0] if sat else None),
               S_est=(2 * sat[0] if sat else None),
               note=("key rank 恢复到 rank(0)+95%% 到随机水平（目标 %.2f）的最小 s"
                     % target) if sat else "no saturation within scanned range")
    r2b["target_rank"] = target

    out = dict(meta=dict(curve=str(CURVE), seeds=seeds, dirs=dirs, s_values=s_vals,
                         random_rank=RANDOM_RANK),
               curves=dict(acc=acc, ce=ce, rank=rank),
               rules=dict(R1_acc_half=r1, R2_ce_peak_x2=r2, R2b_rank_sat_x2=r2b),
               chosen="R2_ce_peak_x2",
               chosen_S_est=r2["S_est"])
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("acc :", {s: round(acc[s] * 100, 3) for s in s_vals})
    print("ce  :", {s: round(ce[s], 2) for s in s_vals})
    print("rank:", {s: round(rank[s], 2) for s in s_vals})
    print("R1:", r1)
    print("R2:", r2)
    print("R2b:", r2b)
    print("CHOSEN S_est =", r2["S_est"], "->", OUT)

if __name__ == "__main__":
    main()
