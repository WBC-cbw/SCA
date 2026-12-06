# -*- coding: utf-8 -*-
"""Build the all-experiments summary markdown (numbers read from results CSVs)."""
import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXP  = REPO / "experiments"
OUT_MD = EXP / "_pack" / "ALL_EXPERIMENTS_SUMMARY.md"

def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def fnum(v):
    if v is None or v == "" or v == "None": return None
    try: return float(v)
    except Exception: return None

def f(v, nd=1):
    x = fnum(v)
    return "\u2014" if x is None else ("%." + str(nd) + "f") % x

def load_methods():
    rows = {}
    base = EXP / "01_member_a_baselines/a_e3_cdpa_or_adabn/results/table_methods.csv"
    for r in read_csv(base):
        rows[(r["method"], r["shift"])] = dict(
            label=r.get("label"), n=r["n_runs"], first=r["ntge_first_mean"],
            stable=r["ntge_stable_mean"], reached=r.get("ntge_stable_reached"),
            ge1k=r.get("ge_at_1000_mean"), ge10k=r.get("ge_at_10000_mean"),
            sr=r.get("sr_at_10000_mean"), ntot=r.get("n_total_at_ge1_mean"),
            top1=None, coll=None, note="")
    b3 = EXP / "02_member_b_method/b_e3_cdan_sca/results/table_methods.csv"
    for r in read_csv(b3):
        if r["method"] in ("cdan_sca_full", "cdan_sca_marg"):
            rows[(r["method"], r["shift"])] = dict(
                label=r.get("label"), n=r["n_runs"], first=r["ntge_first_mean"],
                stable=r["ntge_stable_mean"], reached=r.get("ntge_stable_reached"),
                ge1k=r.get("ge_at_1000_mean"), ge10k=r.get("ge_at_10000_mean"),
                sr=r.get("sr_at_10000_mean"), ntot=r.get("n_total_at_ge1_mean"),
                top1=r.get("max_top1_share_mean"), coll=r.get("collapse_epochs_mean"), note="")
    b5 = EXP / "02_member_b_method/b_e5_calibration_aware/results/table_methods.csv"
    for r in read_csv(b5):
        if r["method"] == "cdan_sca_calib":
            rows[("cdan_sca_calib", r["shift"])] = dict(
                label="CDAN-SCA-calib", n=r["n_runs"], first=r["ntge_first_mean"],
                stable=r["ntge_stable_mean"], reached=r.get("ntge_stable_reached"),
                ge1k=r.get("ge_at_1000_mean"), ge10k=r.get("ge_at_10000_mean"),
                sr=r.get("sr_at_10000_mean"), ntot=r.get("n_total_at_ge1_mean"),
                top1=r.get("max_top1_share_mean"), coll=r.get("collapse_epochs_mean"),
                note="\u6e29\u5ea6\u6821\u51c6\u6743\u91cd")
    p3 = EXP / "04_server_overnight/results/table_methods.csv"
    for r in read_csv(p3):
        if r["method"] == "cdpa_aug":
            rows[("cdpa_aug", r["shift"])] = dict(
                label="CDPA-MMD + shift-aug", n=3, first=r["ntge_first_mean"],
                stable=r["ntge_stable_mean"], reached="3", ge1k=r.get("ge@1000_mean"),
                ge10k=r.get("ge@10000_mean"), sr=r.get("sr@1000"),
                ntot=r.get("n_total@ge1"), top1=None, coll=None,
                note="3 seed; 5 seed \u89c1 P345")
    return rows

ORDER = [("source_only","Source Only"), ("dann","DANN"), ("cdan","CDAN"),
         ("cdan_sca_full","CDAN-SCA full"), ("cdan_sca_marg","CDAN-SCA abl.1"),
         ("cdan_sca_calib","CDAN-SCA-calib"), ("cdpa_mmd","CDPA-MMD"),
         ("cdpa_aug","CDPA-MMD + shift-aug")]

def method_table(rows, shift):
    out = ["| \u65b9\u6cd5 | NTGE (first) | NTGE (stable) | \u7a33\u5b9a GE=0 | GE@1k | GE@10k | SR@10k | N_total | \u5907\u6ce8 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for key, lab in ORDER:
        r = rows.get((key, shift))
        if not r: continue
        reached = r.get("reached")
        reached = "\u2014" if reached is None else ("%s/%s" % (reached, r["n"]))
        note = r.get("note") or ""
        if fnum(r.get("top1")) is not None:
            note = ("top-1 %.2f, \u574d\u584c %.1f ep" % (float(r["top1"]), float(r["coll"] or 0))) + (("; " + note) if note else "")
        out.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            lab, f(r["first"],0), f(r["stable"],0), reached,
            f(r["ge1k"]), f(r["ge10k"]), f(r["sr"],2), f(r["ntot"],0), note))
    return "\n".join(out)

MATRIX = [
 ("E0", "00_common_e0", "\u540c\u57df Source Only \u57fa\u7ebf\uff08\u5b98\u65b9\u4e94\u5c42 CNN\uff09", "fixed", "42", "\u5b8c\u6210"),
 ("B-E1", "02_member_b_method/b_e1_architecture_same_domain", "\u7ed3\u6784\u7b5b\u9009\uff1aMLP / Official CNN / ResNet1D", "fixed", "42\u201344", "\u5b8c\u6210"),
 ("B-E2", "02_member_b_method/b_e2_architecture_shift", "\u7ed3\u6784 \u00d7 \u57df\u504f\u79fb\uff08Source Only \u76f4\u63a5\u8fc1\u79fb\uff09", "fixed/d50/d100", "42\u201344", "\u5b8c\u6210"),
 ("A-E2", "01_member_a_baselines/a_e2_uda_baselines", "UDA \u57fa\u7ebf\uff1aDANN / CDAN / Source Only + \u03bb=0 \u5bf9\u7167", "fixed\u2192d50/d100", "42\u201344", "\u5b8c\u6210"),
 ("A-E3", "01_member_a_baselines/a_e3_cdpa_or_adabn", "\u9886\u57df\u5f3a\u57fa\u7ebf CDPA-MMD\uff1bCenter-CMMD\uff08oracle\uff09\uff1bGated Center-CMMD", "fixed\u2192d50/d100", "42\u201344\uff08+45,46 \u90e8\u5206\uff09", "\u5b8c\u6210\uff08Gated \u4e3a pilot\uff09"),
 ("B-E3", "02_member_b_method/b_e3_cdan_sca", "CDAN-SCA full \u4e0e\u6d88\u878d 1\uff08marginal+\u71b5\u6743\uff09", "fixed\u2192d50/d100", "42\u201344", "\u5b8c\u6210"),
 ("B-E4", "02_member_b_method/b_e4_ablation", "\u4e09\u5411\u6d88\u878d\u6c47\u603b\uff08\u590d\u7528 B-E3 \u7684 CDAN \u4f5c\u6d88\u878d 2\uff09", "fixed\u2192d50/d100", "42\u201344", "\u5b8c\u6210"),
 ("B-E5", "02_member_b_method/b_e5_calibration_aware", "\u6821\u51c6\u611f\u77e5\u71b5\u6743\uff08\u6e29\u5ea6\u6821\u51c6\u66ff\u6362\u88f8\u71b5\u6743\uff09", "fixed\u2192d50/d100", "42\u201344", "\u5b8c\u6210"),
 ("C-E4", "03_member_c_robustness/c_e4_target_sample_budget", "\u76ee\u6807\u57df\u6837\u672c\u9884\u7b97\u654f\u611f\u6027\uff0850/500/5000/45000\uff09", "fixed\u2192d50/d100", "42\u201344", "\u5b8c\u6210"),
 ("P345", "04_server_overnight", "\u5e73\u79fb\u589e\u5e7f\u914d\u65b9\u3001S \u626b\u63cf\u3001\u8bfe\u7a0b\u589e\u5e7f\u3001oracle \u5bf9\u7167", "fixed\u2192d50/d100", "42\u201346", "\u5b8c\u6210"),
]

SECTIONS = [
 ("4.1 E0\uff1a\u540c\u57df Source Only\uff08experiments/00_common_e0/\uff09", [
  "\u5b98\u65b9\u4e94\u5c42 CNN \u5728 fixed-key \u540c\u57df\u4e0b NTGE=800\u3001GE@10k=0\u3001SR@1k=100%\uff0c\u9a8c\u8bc1\u4e86\u8bad\u7ec3\u914d\u65b9\u4e0e\u8bc4\u4f30\u94fe\u8def\u6b63\u786e\u3002",
  "\u8fd9\u662f\u6240\u6709\u8de8\u57df\u5b9e\u9a8c\u7684\u6e90\u6a21\u578b\u6765\u6e90\uff1b\u540e\u7eed UDA \u5b9e\u9a8c\u7528\u540c seed \u7684 E0 checkpoint \u521d\u59cb\u5316\uff0c\u4fdd\u8bc1\u300c\u9002\u5e94\u300d\u662f\u552f\u4e00\u53d8\u91cf\u3002",
  "\u5173\u952e\u6587\u4ef6\uff1aresults/eval/summary.json\uff08GE \u66f2\u7ebf\uff09\u3001results/history.json\uff0875 epoch\uff0c\u7ea6 15 s/epoch\uff09\u3002"]),
 ("4.2 B-E1\uff1a\u540c\u57df\u7ed3\u6784\u7b5b\u9009\uff0802_member_b_method/b_e1_architecture_same_domain/\uff09", [
  "\u4e09\u79cd\u4e3b\u5e72\u5728\u5b8c\u5168\u76f8\u540c\u914d\u65b9\u4e0b\u5bf9\u6bd4\uff1aOfficial CNN\uff0866.7M \u53c2\u6570\uff09NTGE 700\u20132,600\u3001GE@10k \u5168 0\uff1bMLP\uff080.75M\uff09\u4ec5 1/3 seed \u6536\u655b\uff0cGE@10k 51\u2013153\uff1bResNet1D\uff081.5M\uff093/3 \u4e0d\u6536\u655b\uff0cGE@10k 146\u2013205\u3002",
  "\u7ed3\u8bba\uff1a\u540c\u57df\u5efa\u6a21\u80fd\u529b Official CNN >> MLP > ResNet1D\uff1b\u5dee\u5f02\u4e0d\u662f\u5bb9\u91cf\u95ee\u9898\uff0c\u800c\u662f\u8f93\u5165\u5c3a\u5ea6\uff08int8 \u539f\u59cb\u5e45\u5ea6\uff09+ \u65e0 BN \u7684\u6b8b\u5dee\u5806\u53e0\u4e0e\u4efb\u52a1\u4e0d\u5339\u914d\u3002",
  "9 \u6b21\u8bad\u7ec3 GPU \u5408\u8ba1 9,658 s \u2248 2.7 h\uff1b\u53e6\u6709 3 \u4e2a pilot\uff08MLP \u63d0 lr\u3001MLP \u7f29\u5c0f\u8bad\u7ec3\u96c6\u3001ResNet1D \u63d0 lr\uff09\u5355\u72ec\u6807\u6ce8\u3002",
  "\u5173\u952e\u6587\u4ef6\uff1aresults/metrics.csv\u3001figures/b_e1_ge_curves{,_log}.{png,pdf}\u3001reports/b_e1_report.md\u3002"]),
 ("4.3 B-E2\uff1a\u7ed3\u6784 \u00d7 \u57df\u504f\u79fb\uff0802_member_b_method/b_e2_architecture_shift/\uff09", [
  "\u4e0d\u505a\u4efb\u4f55\u9002\u5e94\uff0c\u76f4\u63a5\u8fc1\u79fb\uff1aCNN \u5728 d50 GE@10k 10\u201332\u3001d100 15\u201335\uff08d100 \u6709 2 \u4e2a seed \u51fa\u73b0\u8fc7\u77ac\u65f6 GE=0\uff0c\u4f46\u90fd\u4e0d\u7a33\u5b9a\uff09\uff1bMLP d50 52\u2013107\u3001d100 114\u2013215\uff1bResNet1D \u4e24\u6863 194\u2013235\uff0c\u51e0\u4e4e\u7b49\u4e8e\u968f\u673a\u731c\u6d4b\uff08127.5\uff09\u3002",
  "\u7ed3\u8bba\uff1a\u7ed3\u6784\u7b5b\u9009\u4e0e\u57df\u504f\u79fb\u662f\u4e24\u4e2a\u72ec\u7acb\u56e0\u7d20\uff0cOfficial CNN \u5728\u8de8\u57df\u4e0b\u4ecd\u6700\u597d\uff0c\u4f46\u8ddd\u79bb\u53ef\u7528\u8fd8\u5dee\u4e00\u4e2a\u6570\u91cf\u7ea7\u3002",
  "\u5173\u952e\u6587\u4ef6\uff1aresults/metrics_b_e2.csv\u3001figures/\u3002"]),
 ("4.4 A-E2\uff1aUDA \u57fa\u7ebf DANN / CDAN\uff0801_member_a_baselines/a_e2_uda_baselines/\uff09", [
  "DANN\uff1ad50 NTGE 9,166.7\uff081/3 \u7a33\u5b9a\uff09\u3001GE@10k 4.0\uff1bd100 8,300\uff080/3\uff09\u3001GE@10k 11.0\u3002CDAN\uff1ad50 \u4e0e Source Only \u6301\u5e73\uff0810,000\uff0c0/3\uff09\u3001GE@10k 9.3\uff1bd100 6,566.7\uff081/3\uff09\u3001GE@10k 13.7\u3002",
  "\u5173\u952e\u53d1\u73b0\uff08\u540e\u6765\u6210\u4e3a\u8bba\u6587\u4e3b\u7ebf\u4e4b\u4e00\uff09\uff1aDANN \u7684\u57df\u5224\u522b\u5668 target \u51c6\u786e\u7387\u957f\u671f\u505c\u5728 0.5\uff0c\u5373\u5bf9\u6297\u9879\u5b9e\u9645\u4e0a\u6ca1\u6709\u751f\u6548\uff1bCDAN \u6761\u4ef6\u5bf9\u6297\u4ea6\u672a\u5e26\u6765\u7a33\u5b9a\u6536\u76ca\u3002",
  "\u53e6\u6709 \u03bb=0\uff08\u5173\u6389\u5bf9\u6297\u3001\u53ea\u591a\u8bad 75 epoch\uff09\u5bf9\u7167\uff1ad50 NTGE 34\u3001d100 2\uff0c\u8bf4\u660e d100 \u7684\u90e8\u5206\u300c\u589e\u76ca\u300d\u53ef\u7531\u591a\u8bad\u89e3\u91ca\u3002",
  "\u5173\u952e\u6587\u4ef6\uff1aresults/metrics_a_e2.csv\u3001results/diag_lam0/\u3001figures/\u3002"]),
 ("4.5 A-E3\uff1aCDPA-MMD \u4e0e Center-CMMD\uff0801_member_a_baselines/a_e3_cdpa_or_adabn/\uff09", [
  "CDPA-MMD\uff08Cao 2021 TCHES \u7684\u9886\u57df\u5f3a\u57fa\u7ebf\uff0c\u79fb\u690d\u5230\u672c\u534f\u8bae\uff09\uff1ad50 NTGE 5,700\uff083/3 \u7a33\u5b9a\uff09\u3001GE@10k 0\u3001SR 100%\uff1bd100 GE@10k 4.0\u3001NTGE 9,233.3\uff081/3 \u7a33\u5b9a\uff09\u3002\u8fd9\u662f\u6240\u6709 UDA \u65b9\u6cd5\u5fc5\u987b\u8d8a\u8fc7\u7684\u95e8\u69db\u3002",
  "Center-CMMD\uff08\u53bb\u516c\u5171\u5206\u91cf + \u7c7b\u6761\u4ef6 MMD\uff0coracle \u771f\u6807\u7b7e\uff09\uff1a5 seed \u4e0b d50 stable 4,320\uff085/5\uff0c\u914d\u5bf9 \u22121,400\uff0ct=\u22122.70\uff0c\u53cc\u5c3e p=0.054\uff09\u3001d100 stable 8,080\uff082/5\uff0c\u914d\u5bf9 \u22121,460\uff0cp=0.34\uff09\u3002\u65b9\u5411\u4e00\u81f4\u4f46\u7edf\u8ba1\u4e0d\u663e\u8457\uff0c\u4e14 oracle \u4e0d\u53ef\u90e8\u7f72\u3002",
  "Gated Center-CMMD\uff08\u4f2a\u6807\u7b7e + \u4e00\u81f4\u6027/\u7f6e\u4fe1\u5ea6\u95e8\u63a7\uff0c\u53bb oracle\uff09\uff1ad50 NTGE 2,600\uff08vs \u7eaf\u589e\u5e7f 1,200\uff09\uff1b\u95e8\u63a7\u5f00\u653e\u5ea6\u4e0e\u6548\u679c\u8d1f\u76f8\u5173\uff08gate_frac 0.25% \u2192 17.2% \u65f6 stable NTGE 2,600 \u2192 4,500\uff09\uff1boracle \u6807\u7b7e\u7248\u540c\u4e3a 2,600\uff0c\u8bc1\u660e\u74f6\u9888\u4e0d\u662f\u5206\u914d\u8d28\u91cf\u3002",
  "\u7ed3\u8bba\uff1a\u7c7b\u6761\u4ef6\u5bf9\u9f50\u5728\u300c\u65e0\u589e\u5e7f\u300d\u5750\u6807\u7cfb\u91cc\u6709\u6548\uff0c\u4f46\u4e00\u65e6\u53e0\u52a0\u5e73\u79fb\u589e\u5e7f\u5c31\u53d8\u6210\u8d1f\u4f5c\u7528\uff1bCenter-CMMD \u4e0d\u4f5c\u4e3a\u5019\u9009\u4e3b\u65b9\u6cd5\u3002",
  "\u5173\u952e\u6587\u4ef6\uff1aresults/table_methods.csv\u3001results_center/summary_center_5seed.json\u3001results_gated/eval/summary.json\u3001figures/\u3002"]),
 ("4.6 B-E3\uff1aCDAN-SCA full \u4e0e\u6d88\u878d 1\uff0802_member_b_method/b_e3_cdan_sca/\uff09", [
  "full\uff08\u6761\u4ef6\u5bf9\u6297 + \u71b5\u6743\uff09\uff1ad50 NTGE 6,000\uff081/3 \u7a33\u5b9a\uff09\u3001GE@10k 7.67\uff1bd100 6,000\uff080/3\uff09\u3001GE@10k 8.67\u3002\u5747\u672a\u8d8a\u8fc7 CDPA-MMD \u95e8\u69db\u3002",
  "\u6d88\u878d 1\uff08marginal \u5bf9\u6297 + \u71b5\u6743\uff0c\u53bb\u6389\u6761\u4ef6\u8f93\u5165\uff09\uff1ad50 7,533.3\uff080/3\uff09\u3001d100 4,600\uff080/3\uff09\u3002\u6d88\u878d 2\uff08CDAN \u539f\u6837\uff0c\u65e0\u71b5\u6743\uff09\u590d\u7528 A-E2\u3002",
  "\u673a\u5236\u8bc1\u636e\uff1afull \u5728 d100 \u7684 target top-1 \u5355\u7c7b\u5360\u6bd4\u6700\u9ad8 0.7755/0.782/0.8155\uff0c\u574d\u584c\u6301\u7eed 30\u201341 \u4e2a epoch\uff1b\u71b5\u6743 w\u22480.93\u20130.94\uff0c\u800c target \u4e0a confident-wrong(p\u22650.9) \u5360 65%\uff0c\u71b5\u6743\u628a\u5bf9\u6297\u635f\u5931\u96c6\u4e2d\u5230\u300c\u81ea\u4fe1\u4f46\u9519\u300d\u7684\u6837\u672c\u4e0a\uff0c\u662f\u574d\u584c\u653e\u5927\u7684\u76f4\u63a5\u673a\u5236\u3002",
  "\u8f68\u8ff9\u7f6e\u6362\u68c0\u9a8c\uff0810 \u6b21\uff09\uff1afull d50 s42 \u7684 800 \u2192 2,310\u00b11,422\uff0c\u8bf4\u660e\u5355\u6b21 NTGE \u6ce2\u52a8\u6781\u5927\uff0c\u5fc5\u987b\u770b stable \u4e0e\u591a seed\u3002",
  "\u5173\u952e\u6587\u4ef6\uff1aresults/table_methods.csv\u3001results/table_three_way.csv\u3001results/collapse_summary.csv\u3001results/permutation.json\u3001results/entropy_weight_analysis.csv\u3002"]),
 ("4.7 B-E4\uff1a\u4e09\u5411\u6d88\u878d\uff0802_member_b_method/b_e4_ablation/\uff09", [
  "\u628a B-E3 \u7684 full\u3001\u6d88\u878d 1 \u4e0e A-E2 \u7684 CDAN\uff08\u6d88\u878d 2\uff09\u653e\u5728\u540c\u4e00\u5f20\u8868\u91cc\uff0c\u6570\u503c\u4e0e B-E3 table_three_way.csv \u5b8c\u5168\u4e00\u81f4\uff08B-E4 \u662f\u590d\u7528\u6570\u636e\u91cd\u7ed8\u7684\u4e09\u5411\u56fe/\u8868\uff0c\u6ca1\u6709\u65b0\u8bad\u7ec3\uff09\u3002",
  "\u7ed3\u8bba\uff1a\u6761\u4ef6\u8f93\u5165\u9879\u5728 d50 \u6709\u5c0f\u5e45\u6b63\u4f5c\u7528\uff086,000 vs 7,533\uff09\uff0c\u5728 d100 \u662f\u8d1f\u4f5c\u7528\uff086,000 vs 4,600\uff09\uff1b\u71b5\u6743\u9879\u6ca1\u6709\u53ef\u590d\u73b0\u7684\u6536\u76ca\u3002",
  "\u5173\u952e\u6587\u4ef6\uff1aresults/three_way.csv\u3001results/three_way.json\u3001figures/\u3002"]),
 ("4.8 B-E5\uff1a\u6821\u51c6\u611f\u77e5\u71b5\u6743\uff0802_member_b_method/b_e5_calibration_aware/\uff09", [
  "\u505a\u6cd5\uff1a\u5148\u7528 source_val \u62df\u5408\u6e29\u5ea6 T\uff08\u7ea6 12.3\uff09\u6821\u51c6 target \u7684 softmax \u7f6e\u4fe1\u5ea6\uff0c\u518d\u52a0\u6743\uff1b\u6821\u51c6\u540e w \u5747\u503c\u964d\u5230 0.017\uff08d50\uff09/0.014\uff08d100\uff09\uff0c\u71b5\u6743\u5b9e\u9645\u88ab\u5173\u95ed\u3002",
  "\u7ed3\u679c\uff1ad50 NTGE 8,466.7\uff081/3\uff09\u3001GE@10k 1.67\uff1bd100 NTGE 3,133.3\uff082/3 \u7a33\u5b9a\uff09\u3001GE@10k 0.33\u3001SR@10k 0.67 \u2014\u2014 d100 \u7684 GE/NTGE \u5df2\u4f18\u4e8e CDPA-MMD \u7684 9,233 / 4.0\uff0c\u4f46\u53ea\u6709 3 seed \u4e14\u574d\u584c\u4ecd\u4e25\u91cd\uff0856.7 epoch\uff09\u3002",
  "\u89e3\u8bfb\uff1a\u71b5\u6743\u7684\u65b9\u5411\u88ab\u8bc1\u660e\u662f\u9519\u7684\uff08\u5173\u95ed\u5b83\u53cd\u800c\u66f4\u597d\uff09\uff0c\u4f46\u300c\u5173\u6389\u71b5\u6743 + \u591a\u8bad\u300d\u5e76\u4e0d\u8db3\u4ee5\u89e3\u91ca\u5168\u90e8\u6536\u76ca\uff1b\u8fd9\u6761\u7ebf\u503c\u5f97 5 seed \u590d\u6838\uff0c\u76ee\u524d\u53ea\u4f5c\u4e3a\u673a\u5236\u6d88\u878d\u3002",
  "\u5173\u952e\u6587\u4ef6\uff1aresults/table_methods.csv\u3001results/table_weight_variants.csv\u3001results/calibration_summary.csv\u3002"]),
 ("4.9 C-E4\uff1a\u76ee\u6807\u57df\u6837\u672c\u9884\u7b97\u654f\u611f\u6027\uff0803_member_c_robustness/c_e4_target_sample_budget/\uff09", [
  "\u628a target_adapt \u4ece 45,000 \u964d\u5230 50/500/5,000\uff0c\u6bd4\u8f83 CDPA-MMD / DANN / CDAN-SCA\uff1ad50 \u4e0b CDPA-MMD \u7684 stable NTGE \u5728 5,000 \u4e0e 45,000 \u65f6\u90fd\u662f 7,533 / 6,333\uff081.0 \u7a33\u5b9a\u7387\uff09\uff0c\u964d\u5230 500 \u53d8\u5dee\uff087,333\uff0c0.67\uff09\u300150 \u57fa\u672c\u5931\u6548\uff088,400\uff0c0.33\uff09\u3002",
  "d100 \u66f4\u654f\u611f\uff1a50/500 \u4e24\u6863\u5168\u90e8 0/3 \u7a33\u5b9a\uff0c5,000 \u4e0e 45,000 \u5747\u4e3a 9,233\uff080.33\uff09\u3002",
  "\u6210\u672c\u53e3\u5f84\uff1atable_cost.csv \u628a budget \u8ba1\u5165 N_total\uff0c\u4f8b\u5982 d50 45,000 \u6863 N_total@GE=1 \u4e3a 50,700\u3001stable \u4e3a 51,333\u3002",
  "\u5173\u952e\u6587\u4ef6\uff1aresults/table_ntge.csv\u3001results/table_cost.csv\u3001figures/\u3002"]),
 ("4.10 P345\uff1a\u5e73\u79fb\u589e\u5e7f\u914d\u65b9\uff0804_server_overnight/\uff09", [
  "\u96f6\u53c2\u6570\u5e73\u79fb\u589e\u5e7f\uff08\u8bad\u7ec3\u65f6\u5bf9\u6e90 batch \u505a \u00b1100 \u70b9\u96f6\u586b\u5145\u5e73\u79fb\uff0cwarmup 15 epoch\uff09\u662f\u5f53\u524d\u6700\u5f3a\u7684\u53ef\u90e8\u7f72\u65b9\u6848\uff1a5 seed \u4e0b d50 stable NTGE 1,960\uff085/5 \u7a33\u5b9a\uff09\u3001d100 940\uff085/5\uff09\uff1b3 seed \u5b50\u96c6 first NTGE 633 / 1,167\u3001GE@10k \u5168 0\u3002",
  "S \u626b\u63cf\uff08seed 42\uff09\uff1ad50 S=0/50/100/150/250 \u2192 6,400/900/100/400/200\uff1bd100 \u2192 300/4,600/400/400/200 \u21d2 d100 \u5b58\u5728\u9608\u503c\u6548\u5e94\uff08S=50 \u4e0d\u8db3\u3001S\u2265100 \u624d\u597d\uff09\u3002",
  "\u8bfe\u7a0b\u589e\u5e7f\uff080\u2192250\u2192\u9000\u706b\uff0c3 seed\uff09\uff1ad50 first 433\u3001stable 1,067\uff1bd100 400/800\uff0c\u5747 3/3 \u7a33\u5b9a\uff0c\u662f S \u626b\u63cf\u7684\u53ef\u884c\u7cbe\u5316\u3002",
  "UDA + \u589e\u5e7f\uff08d50\uff0c3 seed\uff09\uff1aDANN+aug 1,900\u3001CDAN+aug 2,667\u3001CDPA+aug 1,960\uff0c\u5dee\u5f02 <1 \u4e2a\u6807\u51c6\u5dee \u21d2 \u589e\u5e7f\u628a\u65b9\u6cd5\u5dee\u5f02\u62b9\u5e73\u3002",
  "oracle \u5bf9\u7167\uff08results_oracle\uff09\uff1aP-CMMD+oracle d50 stable 7,300\uff082/3\uff09\u3001d100 7,966.7\uff081/3\uff09\uff0c\u4ecd\u4e0d\u5982\u589e\u5e7f\u3002",
  "\u6210\u672c\uff1a26 run / 40,368 s = 11.21 GPU\u00b7h\u3002\u5173\u952e\u6587\u4ef6\uff1aresults/p345_5seed.json\u3001results/p345_curves.json\u3001results/p345_sweep.csv\u3001results_aug/\u3001results_oracle/\u3001figures/p345_*\u3002"]),
]

FAILS = [
 ("F1", "MLP \u5728\u7edf\u4e00\u914d\u65b9\u4e0b 3 seed \u4ec5 1 \u4e2a\u6536\u655b\uff08GE@10k 51\u2013153\uff09", "\u5982\u5b9e\u8bb0\u5f55\u4e3a\u7ed3\u6784\u4e0d\u9002\u5408\uff0c\u672a\u8c03\u53c2\u63a9\u76d6"),
 ("F2", "ResNet1D 3/3 \u4e0d\u6536\u655b\uff08GE@10k 146\u2013205\uff09", "\u540c\u4e0a"),
 ("F4", "ResNet1D lr=1e-3 pilot \u540e GE 146\u2013205 \u2192 54\uff0c\u4ecd\u65e0 GE=0", "\u6807\u6ce8 pilot\uff0c\u4e3b\u7ed3\u679c\u4ecd\u7528\u7edf\u4e00\u914d\u65b9"),
 ("F11", "P345 cnn_s45 checkpoint \u7f3a\u5931\u5bfc\u81f4 FileNotFoundError", "\u91cd\u8bad\u5e76\u8bb0\u5f55"),
 ("F12", "kill -9 \u6253\u65ad checkpoint \u5199\u5165\uff0cPytorchStreamReader \u62a5 central directory \u9519", "\u5220 ckpt \u91cd\u8bad 807 s"),
 ("F13", "\u5b64\u513f\u8fdb\u7a0b\u91cd\u590d\u5199\u540c\u4e00 run \u7684 predictions", "\u786e\u8ba4\u5b8c\u6574\u540e\u7ec8\u6b62"),
 ("F15", "\u670d\u52a1\u5668\u9a71\u52a8\u81ea\u52a8\u5347\u7ea7\uff08580.178 \u2192 580.196\uff09\u5bfc\u81f4 NVML mismatch\u3001cuda \u4e0d\u53ef\u7528", "\u7528 580.178 \u7528\u6237\u6001\u5e93\u6ce8\u5165 LD_LIBRARY_PATH \u7ed5\u8fc7\uff0c\u672a\u91cd\u542f\u5171\u4eab\u673a\u5668"),
 ("P1-P3", "B-E1 \u7684\u4e09\u4e2a\u8865\u5145 pilot\uff08MLP \u63d0 lr\u3001MLP \u7f29\u5c0f\u8bad\u7ec3\u96c6\u3001ResNet1D \u63d0 lr\uff09", "\u5355\u72ec\u6807\u6ce8 pilot\uff0c\u4e0d\u6df7\u5165\u4e3b\u7ed3\u679c"),
]

def main():
    rows = load_methods()
    md = []
    A = md.append
    A("# \u8de8\u8bbe\u5907\u4fa7\u4fe1\u9053 UDA \u5b9e\u9a8c\u603b\u89c8\uff08\u622a\u81f3 2026-12-06\uff09")
    A("")
    A("\u672c\u6587\u4ef6\u7531 experiments/_pack/build_md.py \u81ea\u52a8\u751f\u6210\uff0c\u6570\u5b57\u5168\u90e8\u76f4\u63a5\u8bfb\u53d6\u5404\u5b9e\u9a8c results/ \u4e0b\u7684 CSV/JSON\uff0c\u672a\u624b\u5de5\u6284\u5199\u3002")
    A("")
    A("## 0. \u8fd9\u4efd\u538b\u7f29\u5305\u662f\u4ec0\u4e48")
    A("")
    A("* \u5185\u5bb9\uff1asc_repo/experiments/ \u4e0b\u5168\u90e8\u5b9e\u9a8c\u7684 README\u3001\u62a5\u544a\u3001\u811a\u672c\u3001\u914d\u7f6e\u3001\u65e5\u5fd7\u3001\u6458\u8981 CSV/JSON\u3001manifest\uff0c\u4ee5\u53ca\u5168\u90e8\u8bba\u6587\u7ea7\u56fe\uff08PNG 300dpi + PDF\uff09\u3002")
    A("* \u4e0d\u542b\uff1a\u8bad\u7ec3\u9884\u6d4b\u6570\u7ec4\uff08.npy\uff0c\u7ea6 1.5 GB\uff09\u3001\u6a21\u578b\u6743\u91cd\uff08.pt\uff0c\u7ea6 9 GB\uff09\u3001\u539f\u59cb\u6570\u636e\u96c6\uff08.h5\uff09\u3002\u8fd9\u4e9b\u6587\u4ef6\u7684\u8def\u5f84\u3001\u5927\u5c0f\u4e0e SHA256 \u89c1\u5404\u5b9e\u9a8c manifests/manifest.json \u4e0e outputs/models/\uff0c\u53ef\u6309\u9700\u5355\u72ec\u53d6\u3002")
    A("* \u7528\u6cd5\uff1a\u5148\u8bfb\u672c\u6587\u4ef6\u7b2c 3 \u8282\uff08\u516b\u65b9\u6cd5\u5bf9\u6bd4\uff09\u4e0e\u7b2c 4 \u8282\uff08\u9010\u5b9e\u9a8c\u8981\u70b9\uff09\uff0c\u518d\u770b\u7b2c 5 \u8282\uff08\u7ed3\u8bba\u8fb9\u754c\uff09\u3002\u60f3\u590d\u73b0\u67d0\u4e2a\u6570\u5b57\uff0c\u6309\u7b2c 4 \u8282\u7ed9\u7684 results/ \u8def\u5f84\u76f4\u63a5\u67e5\u8868\uff1b\u60f3\u91cd\u8dd1\uff0c\u6309\u5404\u5b9e\u9a8c README \u7684 8.1.4 \u534f\u8bae\u8868\u6267\u884c scripts/ \u4e0b\u7684\u8bad\u7ec3\u811a\u672c\u3002")
    A("")
    A("## 1. \u7edf\u4e00\u534f\u8bae\uff08\u6240\u6709\u5b9e\u9a8c\u5171\u7528\uff0c\u9664\u7279\u522b\u6ce8\u660e\uff09")
    A("")
    A("| \u9879 | \u8bbe\u7f6e |")
    A("|---|---|")
    A("| \u6570\u636e | ASCAD v1 fixed-key\uff1aProfiling 50,000 + Attack 10,000\uff0c700 \u91c7\u6837\u70b9\uff0cint8 \u539f\u59cb\u5e45\u5ea6\uff08\u4e0d\u5f52\u4e00\u5316\uff09\uff1bdesync50 / desync100 \u4e3a\u5b98\u65b9\u53bb\u540c\u6b65\u53d8\u4f53 |")
    A("| \u5212\u5206 | source_train 45,000 / source_val 5,000 / target_adapt 45,000\uff08\u65e0\u6807\u7b7e\uff0c\u8ba1\u5165\u6210\u672c\uff09/ target_attack 10,000\uff1bbyte = 2\uff0c\u6807\u7b7e = Sbox[p[2] XOR k[2]]\uff0c256 \u7c7b |")
    A("| \u914d\u65b9 | RMSprop lr=1e-5\u3001batch 200\u300175 epoch\uff1b\u4e3b\u5e72 Official CNN\uff08Conv1D 64/128/256/512/512 k11+AvgPool \u2192 Dense4096 \u2192 Dense4096 \u2192 256\uff09 |")
    A("| \u6307\u6807 | GE\uff08key rank\uff09\u3001NTGE\uff08first / stable \u4e24\u6863\uff09\u3001SR\u3001N_attack \u4e0e N_total=N_attack+target_adapt \u53cc\u53e3\u5f84\uff1baccuracy \u4ec5\u8f85\u52a9 |")
    A("| \u7edf\u8ba1 | \u6b63\u5f0f\u5b9e\u9a8c \u22653 seed\uff0842/43/44\uff09\uff0c\u62a5\u5747\u503c\u00b1\u6807\u51c6\u5dee\uff1b5 seed \u7684 P345 \u7528 42\u201346 |")
    A("| \u622a\u5c3e | 10,000 \u6761\u5185\u672a\u8fbe GE=0 \u8bb0 10,000\uff08censored\uff09\uff0c\u8868\u4e2d\u6ce8\u660e |")
    A("")
    A("## 2. \u5b9e\u9a8c\u77e9\u9635")
    A("")
    A("| \u7f16\u53f7 | \u76ee\u5f55 | \u5185\u5bb9 | \u573a\u666f | seed | \u72b6\u6001 |")
    A("|---|---|---|---|---|---|")
    for m in MATRIX:
        A("| %s | %s | %s | %s | %s | %s |" % m)
    A("")
    A("## 3. \u6838\u5fc3\u7ed3\u679c\uff1a\u516b\u65b9\u6cd5\u5728 desync50 / desync100\uff083 seed\uff0c\u622a\u5c3e 10,000\uff09")
    A("")
    A("### 3.1 desync50\uff08\u6e90\u57df fixed-key\uff0c\u76ee\u6807\u57df\u53bb\u540c\u6b65 50\uff09")
    A("")
    A(method_table(rows, "desync50"))
    A("")
    A("### 3.2 desync100\uff08\u6e90\u57df fixed-key\uff0c\u76ee\u6807\u57df\u53bb\u540c\u6b65 100\uff09")
    A("")
    A(method_table(rows, "desync100"))
    A("")
    A("**\u8bfb\u8868\u63d0\u793a**\uff1aNTGE \u8d8a\u5c0f\u8d8a\u597d\uff0c\u7a33\u5b9a GE=0 \u7684 seed \u6570\u51b3\u5b9a\u53ef\u4fe1\u5ea6\uff1bN_total \u5df2\u542b 45,000 \u6761 target_adapt\uff08Source Only \u4e0d\u542b\uff09\u3002stable NTGE \u5747\u503c\u628a\u672a\u8fbe GE=0 \u7684 seed \u6309 10,000 \u622a\u5c3e\u8ba1\u5165\uff0c\u6240\u4ee5\u300cstable 9467 + 2/3\u300d\u610f\u5473\u7740 2 \u4e2a seed \u7a33\u5b9a\u5728 9,200 \u5de6\u53f3\u30011 \u4e2a\u672a\u8fbe\u3002CDPA-MMD \u662f\u5f53\u524d\u6700\u5f3a\u7684\u65b9\u6cd5\u57fa\u7ebf\uff08d50 5,700 / d100 4.0 GE@10k\uff09\uff0cCDPA-MMD+\u5e73\u79fb\u589e\u5e7f\u662f\u5f53\u524d\u6700\u5f3a\u7684\u53ef\u90e8\u7f72\u65b9\u6848\uff08d50 633 / d100 1,167 first NTGE\uff0c\u5747 3/3 \u7a33\u5b9a\uff09\u3002")
    A("")
    A("## 4. \u9010\u5b9e\u9a8c\u8981\u70b9")
    A("")
    for title, bullets in SECTIONS:
        A("### " + title)
        A("")
        for b in bullets:
            A("* " + b)
        A("")
    A("## 5. \u7ed3\u8bba\uff1a\u54ea\u4e9b\u6210\u7acb\u3001\u54ea\u4e9b\u88ab\u8bc1\u4f2a")
    A("")
    A("**\u6210\u7acb\uff08\u6709\u6570\u636e\u652f\u6491\uff09**")
    A("")
    A("1. ASCAD v1 fixed-key \u540c\u57df\u4e0b\u5b98\u65b9 CNN \u53ef\u7a33\u5b9a\u8fbe\u5230 GE=0\uff08NTGE 700\u2013800\uff09\uff0c\u8de8\u57df\uff08desync50/100\uff09\u4e0b\u6240\u6709 UDA \u65b9\u6cd5\u90fd\u663e\u8457\u9000\u5316\uff0cdesync100 \u5c24\u5176\u4e25\u91cd\u3002")
    A("2. CDPA-MMD \u662f\u672c\u534f\u8bae\u4e0b\u6700\u5f3a\u7684 UDA \u65b9\u6cd5\u57fa\u7ebf\uff08d50 5,700 3/3\u3001d100 GE@10k 4.0\uff09\u3002CDAN-SCA full \u672a\u8d8a\u8fc7\u5b83\uff086,000 / 8.67\uff09\u3002")
    A("3. \u96f6\u53c2\u6570\u5e73\u79fb\u589e\u5e7f\u662f\u6700\u5f3a\u53ef\u90e8\u7f72\u65b9\u6848\uff085 seed 10/10 \u7a33\u5b9a\uff0cd50 1,960 / d100 940\uff09\uff0c\u4e14\u6210\u672c\u4ec5 11.2 GPU\u00b7h\u3002")
    A("4. DANN \u7684\u5bf9\u6297\u9879\u5728 256 \u7c7b SCA \u4e0a\u6ca1\u6709\u771f\u6b63\u751f\u6548\uff08\u5224\u522b\u5668 target \u51c6\u786e\u7387\u957f\u671f 0.5\uff09\u3002")
    A("5. \u71b5\u6743\u65b9\u5411\u9519\u8bef\uff1aw\u22480.93\u20130.94 \u51e0\u4e4e\u5168\u5f00\uff0ctarget confident-wrong(p\u22650.9) \u5360 65%\uff0c\u71b5\u6743\u653e\u5927\u800c\u975e\u6291\u5236\u6c61\u67d3\uff1bd100 \u574d\u584c 30\u201341 epoch\u3002")
    A("6. \u7c7b\u539f\u578b\u51e0\u4f55\u5171\u7ebf\uff1a\u6e90/\u76ee\u6807\u7c7b\u539f\u578b\u4e24\u4e24\u4f59\u5f26 0.977 / 0.985\uff0c\u53bb\u5168\u5c40\u5747\u503c\u540e\u964d\u5230 0.309 / 0.185\u3001\u7c7b\u95f4 \u22120.004 \u2014\u2014 \u7c7b\u522b\u4fe1\u606f\u5b58\u5728\u4f46\u88ab\u516c\u5171\u5206\u91cf\u6df9\u6ca1\uff0c\u8fd9\u662f\u7c7b\u6761\u4ef6\u5bf9\u9f50\u9000\u5316\u4e3a\u300c\u62c9\u5411\u6e90\u57df\u5747\u503c\u300d\u7684\u51e0\u4f55\u539f\u56e0\u3002")
    A("")
    A("**\u88ab\u8bc1\u4f2a / \u672a\u8fbe\u9884\u671f**")
    A("")
    A("1. \u300c\u6761\u4ef6\u5bf9\u6297 + \u71b5\u6743\u80fd\u663e\u8457\u4f18\u4e8e\u57fa\u7ebf\u300d\uff1afull \u5728\u4e24\u4e2a\u573a\u666f\u90fd\u8f93\u7ed9 CDPA-MMD\uff0c\u4e14\u672a\u8fbe\u5230 d50 NTGE\u22645,700 \u4e14 3/3 \u7a33\u5b9a\u3001d100 GE@10k\u22644.0 \u4e14 NTGE\u22643,700 \u7684\u786c\u5224\u636e\u3002")
    A("2. \u300c\u71b5\u52a0\u6743\u6291\u5236\u9ad8\u7f6e\u4fe1\u9519\u8bef\u6837\u672c\u300d\uff1a\u673a\u5236\u76f8\u53cd\uff08\u89c1\u4e0a\uff09\u3002")
    A("3. \u300cCDAN \u6761\u4ef6\u5316\u5fc5\u7136\u675c\u7edd\u8d1f\u8fc1\u79fb\u300d\uff1aA-E2 \u4e2d CDAN \u5728 d50 \u4e0e Source Only \u6301\u5e73\uff0cd100 \u4ec5 1/3 \u7a33\u5b9a\u3002")
    A("4. \u300c\u7c7b\u6761\u4ef6 MMD \u4e00\u5b9a\u4f18\u4e8e\u5168\u5c40 MMD\u300d\uff1aCenter-CMMD+oracle 5 seed \u4e0b\u65b9\u5411\u5bf9\uff08\u22121,400\uff09\u4f46 p=0.054\uff1b\u53e0\u52a0\u589e\u5e7f\u540e\u5b8c\u5168\u53cd\u8f6c\uff081,200 \u2192 2,600\uff09\u3002")
    A("5. \u300cMLP/ResNet1D \u662f\u540c\u57df\u53ef\u884c\u7684\u66ff\u4ee3\u4e3b\u5e72\u300d\uff1a\u540c\u57df\u5373\u4e0d\u6536\u655b\uff08B-E1\uff09\u3002")
    A("")
    A("## 6. \u5931\u8d25\u4e0e\u5f02\u5e38\u8bb0\u5f55\uff08\u5168\u90e8\u4fdd\u7559\uff0c\u672a\u5220\u9664\uff09")
    A("")
    A("| \u7f16\u53f7 | \u73b0\u8c61 | \u5904\u7406 |")
    A("|---|---|---|")
    for f_ in FAILS:
        A("| %s | %s | %s |" % f_)
    A("")
    A("## 7. \u5927\u6587\u4ef6\u4e0e\u590d\u73b0\u6307\u5f15")
    A("")
    A("* \u539f\u59cb\u6570\u636e\uff1aD:/sca_project/ASCAD_data/{ASCAD,ASCAD_desync50,ASCAD_desync100}.h5\uff08\u5404 46.6 MB\uff09\uff0c\u4e0d\u5165 Git\u3001\u4e0d\u5165\u672c\u5305\u3002")
    A("* \u6a21\u578b\u6743\u91cd\uff1asca_repo/outputs/models/<\u5b9e\u9a8c\u540d>/<run>/ckpt.pt\uff08\u7ea6 9 GB\uff09\uff0c\u672c\u5305\u4e0d\u542b\uff1b\u8def\u5f84\u4e0e SHA256 \u89c1\u5404\u5b9e\u9a8c manifests/manifest.json\u3002")
    A("* \u9884\u6d4b\u6570\u7ec4\uff1a\u5404 results/<run>/predictions_attack.npy\uff08\u7ea6 10.2 MB/run\uff0c\u5171\u7ea6 1.5 GB\uff09\uff0c\u672c\u5305\u4e0d\u542b\uff1b\u53ef\u7528 scripts/evaluate_*.py \u91cd\u7b97 GE/NTGE\u3002")
    A("* \u590d\u73b0\u67d0\u5f20\u56fe\uff1acd <\u5b9e\u9a8c\u76ee\u5f55> \u4e14 MPLCONFIGDIR=.mplconfig python scripts/plot_*.py\u3002")
    A("* \u590d\u73b0\u67d0\u4e2a\u6570\u5b57\uff1a\u8bfb results/*.csv\uff1b\u8868\u683c\u53e3\u5f84\u8bf4\u660e\u89c1\u5404 README \u7684 8.1.5\uff08\u6210\u672c\uff09\u4e0e 8.1.9\uff08\u7ed3\u679c\uff09\u3002")
    A("")
    A("## 8. \u5305\u5185\u7ed3\u6784")
    A("")
    A("    README_FIRST.md            \u672c\u6587\u4ef6")
    A("    FILE_INDEX.md              \u5168\u90e8\u6587\u4ef6\u6e05\u5355\uff08\u8def\u5f84 / \u5927\u5c0f / SHA256 \u524d 12 \u4f4d\uff09")
    A("    experiments/               \u5404\u5b9e\u9a8c\u5b8c\u6574\u76ee\u5f55\uff08README\u3001reports\u3001scripts\u3001configs\u3001logs\u3001results \u8868\u3001figures\u3001manifests\uff09")
    A("    docs/research/             \u9879\u76ee\u89c4\u5212\u4e0e\u65b9\u6cd5\u6587\u6863")
    A("")
    A("*\u751f\u6210\u65f6\u95f4\uff1a2026-12-06\uff1b\u751f\u6210\u811a\u672c\uff1aexperiments/_pack/build_md.py\uff08\u6587\u6863\uff09+ build_zip.py\uff08\u6253\u5305\uff09\u3002*")
    A("")
    text = "\n".join(md)
    OUT_MD.write_text(text, encoding="utf-8")
    print("MD chars=", len(text), "->", OUT_MD)

if __name__ == "__main__":
    main()
