#!/usr/bin/env python3
"""机制证据表：把分散在 A-E2 / B-E3 / B-E5 / oracle / 位置 / 2x2 / budget 的关键数字汇总。"""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
RES = HERE / "results"
A2 = ROOT / "experiments/01_member_a_baselines/a_e2_uda_baselines/results"
B3 = ROOT / "experiments/02_member_b_method/b_e3_cdan_sca/results"
B5 = ROOT / "experiments/02_member_b_method/b_e5_calibration_aware/results"
O4 = ROOT / "experiments/04_server_overnight/results_oracle"
CENTER = ROOT / "experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/results_center"


def rows_of(path):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try: return float(x)
    except Exception: return None


def main():
    out = []
    # 1. DANN 域判别
    dvals = {}
    for m in ("dann", "cdan"):
        for sh in ("desync50", "desync100"):
            pre, post, tgt = [], [], []
            for s in (42, 43, 44):
                p = A2 / f"{m}_{sh}_s{s}" / "domain_diag.json"
                if not p.exists(): continue
                j = json.loads(p.read_text())
                pre.append(j["before"]["balanced_acc"]); post.append(j["after"]["balanced_acc"]); tgt.append(j["after"]["tgt_acc"])
            if pre:
                dvals[(m, sh)] = (np.mean(pre), np.mean(post), np.mean(tgt))
    txt = "；".join(f"{m.upper()} {sh}: balanced {v[0]:.2f}->{v[1]:.2f}, target {v[2]:.2f}"
                    for (m, sh), v in dvals.items())
    out.append(("对抗是否真的混淆了域", txt + "。λ_adv=0 对照：d50 GE@10k=34（无 GE=0）、d100 仅 transient 400 后回到 2。",
                "判别器仍高准确率分开两域：对抗没有实现域不变；λ=0 也不是主要增益来源。",
                "A-E2 domain_diag.json；results/eval_controls/*_lam0.json"))

    # 2. 熵权重
    ent = [r for r in rows_of(B3 / "entropy_weight_analysis.csv")
           if r["method"] == "cdan_sca_full" and r["side"] == "adapt"]
    enta = [r for r in rows_of(B3 / "entropy_weight_analysis.csv")
            if r["method"] == "cdan_sca_full" and r["side"] == "attack"]
    def mean(rs, k):
        v = [fnum(r[k]) for r in rs if fnum(r[k]) is not None]
        return np.mean(v) if v else float("nan")
    def msh(rs, k, sh):
        v = [fnum(r[k]) for r in rs if r["shift"] == sh and fnum(r[k]) is not None]
        return np.mean(v) if v else float("nan")
    w50, w100 = msh(ent, "w_mean", "desync50"), msh(ent, "w_mean", "desync100")
    H50, H100 = msh(ent, "mean_entropy_nats", "desync50"), msh(ent, "mean_entropy_nats", "desync100")
    cw50, cw100 = msh(enta, "frac_confwrong_ge_0.9", "desync50"), msh(enta, "frac_confwrong_ge_0.9", "desync100")
    coll = rows_of(B3 / "collapse_summary.csv")
    def collmean(sh):
        v = [fnum(r["n_collapse"]) for r in coll if sh in r["run"] and "cdan_sca_full" in r["run"]]
        return np.mean(v) if v else float("nan")
    out.append(("熵加权是否把权重放在该放的样本上",
                f"full 的 target_adapt 平均权重 w={w50:.2f}/{w100:.2f}，预测熵 {H50:.2f}/{H100:.2f} nats；attack 侧 confident-wrong(p≥0.9)={cw50:.2f}/{cw100:.2f}；"
                f"坍塌 epoch 数 d50={collmean('desync50'):.1f}、d100={collmean('desync100'):.1f}。",
                "低熵主要来自过度自信的错误预测：权重集中在 confident-wrong 上，放大而非抑制坍塌。",
                "B-E3 results/entropy_weight_analysis.csv、collapse_summary.csv"))

    # 3. 温度校准
    cal = rows_of(B5 / "calibration_summary.csv")
    def calv(method, sh, calib, k):
        v = [fnum(r[k]) for r in cal if r["method"] == method and r["shift"] == sh and r["calibration"] == calib and r["side"] == "attack"]
        return np.mean(v) if v else float("nan")
    b5 = json.loads((B5 / "summary.json").read_text())["metrics"]
    cal_ntge = {sh: b5["cdan_sca_calib"][sh]["ntge_stable_mean"] for sh in ("desync50", "desync100")}
    out.append(("校准后熵权重是否带来收益",
                f"温度校准把 attack ECE 0.91/0.95 降到 {calv('cdan_sca_calib','desync50','calibrated','ece_15_mean'):.3f}/"
                f"{calv('cdan_sca_calib','desync100','calibrated','ece_15_mean'):.3f}，权重 w=0.02/0.01，"
                f"但 stable NTGE={cal_ntge['desync50']:.0f}/{cal_ntge['desync100']:.0f}（CDPA 6333/9233，aug 1933/1333）；坍塌反而更多。",
                "校准消除了“自信”，但没有把 NTGE 拉回来：失败不在权重选错样本，而在特征/决策本身。",
                "B-E5 results/calibration_summary.csv、summary.json"))

    # 4. oracle
    oc = json.loads((CENTER / "summary_center_5seed.json").read_text())["summary"]
    out.append(("真标签上界有多高",
                f"Center-CMMD+oracle 5 seed：d50 stable {oc['desync50']['center_cmmd_oracle']['ntge_stable_mean']:.0f}"
                f"±{oc['desync50']['center_cmmd_oracle']['ntge_stable_sd']:.0f}（5/5），d100 "
                f"{oc['desync100']['center_cmmd_oracle']['ntge_stable_mean']:.0f}±{oc['desync100']['center_cmmd_oracle']['ntge_stable_sd']:.0f}（2/5）；"
                f"同协议 CDPA-MMD {oc['desync50']['cdpa_mmd_base']['ntge_stable_mean']:.0f}/"
                f"{oc['desync100']['cdpa_mmd_base']['ntge_stable_mean']:.0f}。",
                "即便给真标签，类条件对齐也只改善 24%/15%，仍远差于零参数平移增广（1933/1333）。",
                "A-E3 results_center/summary_center_5seed.json"))

    # 5. 位置敏感度
    pos = json.loads((RES / "position_sensitivity.json").read_text())["results"]
    def posv(arch, s, k):
        vals = []
        for sd in pos.get(arch, {}).values():
            for key, rec in sd.items():
                if key.endswith("_" + str(s)):
                    vals.append(rec[k])
        return np.mean(vals) if vals else float("nan")
    out.append(("位置锁定是否是三结构的普遍瓶颈",
                f"官方 CNN：s=0 acc {posv('cnn',0,'acc')*100:.2f}% → s=10 {posv('cnn',10,'acc')*100:.2f}%，CE "
                f"{posv('cnn',0,'ce'):.1f}→{posv('cnn',100,'ce'):.0f} nats；MLP 全程 acc≈{posv('mlp',0,'acc')*100:.2f}%、CE≈"
                f"{posv('mlp',0,'ce'):.1f}；ResNet1D acc≈{posv('resnet1d',0,'acc')*100:.2f}%、CE 恒≈{posv('resnet1d',0,'ce'):.1f}。",
                "只有 CNN 对平移有系统响应；MLP/ResNet 在 s=0 即接近随机，不能用来支持“位置锁定普遍存在”。",
                "06 results/position_sensitivity.json、fig_position_sensitivity"))

    # 6. 共线性
    col = json.loads((O4 / "collinearity.json").read_text())["runs"]
    def cm(k, sh=None):
        rs = [r for r in col if sh is None or r["shift"] == sh]
        return np.mean([r[k] for r in rs])
    out.append(("类条件对齐为何退化成全局对齐",
                f"源类原型两两余弦 {cm('proto_cos_src','desync50'):.3f}，目标原型 {cm('proto_cos_tgt','desync50'):.3f}/{cm('proto_cos_tgt','desync100'):.3f}；"
                f"去全局均值后源原型 {cm('proto_cos_src_centered'):.3f}、目标样本 {cm('sample_cos_tgt_centered','desync50'):.3f}/"
                f"{cm('sample_cos_tgt_centered','desync100'):.3f}；跨域同类原始 {cm('cross_proto_cos_raw'):.3f}，去均值后 "
                f"{cm('cross_proto_cos_centered','desync50'):.3f}/{cm('cross_proto_cos_centered','desync100'):.3f}。",
                "类信息存在但被公共分量淹没，类条件项实际拉向源域全局均值——这解释了 P-CMMD/Center-CMMD 的小幅收益。",
                "04 results_oracle/collinearity.json"))

    # 7. 2x2
    a2 = json.loads((RES / "aug_2x2_summary.json").read_text())
    def cell(sh, k): return a2[sh][k]
    out.append(("增广与 MMD 各贡献多少",
                f"stable NTGE（no aug→aug）：MMD-only {cell('desync50','mmd_only')['stable_mean']:.0f}/"
                f"{cell('desync100','mmd_only')['stable_mean']:.0f} → aug+MMD {cell('desync50','aug_mmd')['stable_mean']:.0f}/"
                f"{cell('desync100','aug_mmd')['stable_mean']:.0f}；no-MMD {cell('desync50','aug_only')['stable_mean']:.0f}/"
                f"{cell('desync100','aug_only')['stable_mean']:.0f}（aug only）vs Source Only "
                f"{cell('desync50','neither')['stable_mean']:.0f}/{cell('desync100','neither')['stable_mean']:.0f}。",
                "d50 增广单独已把 stable 从 10000 降到 3233，MMD 再降到 1933；d100 增广单独几乎无效（9967），必须叠加 MMD 才到 1333。两档都显示「增广是主增益，但 d100 的跨域仍需要 MMD」。",
                "06 results/aug_2x2_summary.json、fig_aug_before_after"))

    # 8. budget
    bud = rows_of(RES / "tables_budget.csv")
    out.append(("适应轨迹是否值得计入成本",
                "CDPA-MMD stable NTGE @50/500/5k/45k = 8400/7333/7533/6333（d50）；N_total@GE=1 = 5233（500 条）vs 50700（45k 条）。",
                "少量目标轨迹（500 条）已接近全量适应的 NTGE，全量 45k 的 N_total 高一个数量级。",
                "C-E4 tables_budget.csv"))

    # 9. source only
    out.append(("同域改配方能否追上",
                "Source Only 同域 0 GE=0? d50 stable 10000（0/3）、d100 10000（0/3）；CDPA 9233（1/3）。",
                "跨分布的 Source Only 完全失败，说明任务本身有域差，不是训练不足。",
                "06 tables_main.md"))

    lines = ["# Table 2. Mechanism evidence", "",
             "| 问题 | 证据（数值） | 判定 | 数据源 |", "|---|---|---|---|"]
    for q, e, v, s in out:
        lines.append(f"| {q} | {e} | {v} | {s} |")
    (RES / "table_mechanisms.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
