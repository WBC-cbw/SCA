
import json, csv, math
from pathlib import Path

D = Path(r"D:/KimiData/kimi/tasks/2026-10-09/20-25-28-8c596874/sca_repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn")
CE = D / "results_center" / "eval"
AE = D / "results" / "eval"
SEEDS = [42, 43, 44]
CENSOR = 10000.0

def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else None

def agg(vals):
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
    return m, sd

rows = []
for shift in ["desync50", "desync100"]:
    for seed in SEEDS:
        j = load(CE / shift / f"cdpa_center_{shift}_s{seed}.json")
        if j is None:
            print("[miss]", shift, seed); continue
        rows.append(j)

# 逐 seed 表
out = D / "results_center" / "table_center_3seed.csv"
cols = ["shift","seed","ntge_first","ntge_stable","transient_only","ge_at_1000","ge_at_2000","ge_at_5000","ge_at_10000","min_ge","n_zero_points","attack_accuracy","train_seconds","sec_per_epoch_mean","mean_max_softmax","mean_entropy_nats"]
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
print("wrote", out)

# 汇总（3 seed，stable 用 censor 10000）
def summarize(met, shift, seeds=SEEDS):
    fs_, ss_, g10, sr, accs, secs = [], [], [], [], [], []
    n_stable = 0
    for s in seeds:
        r = load(met / shift / f"{'cdpa_center' if met==CE else 'cdpa'}_{shift}_s{s}.json")
        if r is None: continue
        fv = r.get("ntge_first")
        fs_.append(CENSOR if fv is None else float(fv))
        sv = r.get("ntge_stable")
        if sv is None:
            ss_.append(CENSOR)
        else:
            ss_.append(float(sv)); n_stable += 1 if float(sv) <= CENSOR else 0
        g10.append(float(r["ge_at_10000"]))
        accs.append(float(r["attack_accuracy"]))
        secs.append(float(r["sec_per_epoch_mean"]))
    mf, sf = agg(fs_); ms, ss = agg(ss_); mg, sg = agg(g10)
    ma, _ = agg(accs); mc, _ = agg(secs)
    return dict(n=len(fs_), ntge_first_mean=mf, ntge_first_sd=sf, ntge_stable_mean=ms,
                ntge_stable_sd=ss, stable_rate=f"{n_stable}/{len(fs_)}", ge10_mean=mg,
                ge10_sd=sg, acc=ma, sec= mc)

res = {}
for shift in ["desync50", "desync100"]:
    res[shift] = {"center_cmmd_oracle": summarize(CE, shift), "cdpa_mmd_base": summarize(AE, shift)}

print("\n=== 3-seed summary (stable censored at 10k) ===")
for shift, d in res.items():
    for k, v in d.items():
        print(f"{shift:10s} {k:22s} n={v['n']} first={v['ntge_first_mean']:.0f}+-{v['ntge_first_sd']:.0f} "
              f"stable={v['ntge_stable_mean']:.0f}+-{v['ntge_stable_sd']:.0f} rate={v['stable_rate']} "
              f"GE@10k={v['ge10_mean']:.2f}+-{v['ge10_sd']:.2f} acc={v['acc']:.4f} {v['sec']:.1f}s/ep")

# 配对差（同 seed）
print("\n=== paired diff center - base (stable, negative = center better) ===")
for shift in ["desync50", "desync100"]:
    diffs = []
    for s in SEEDS:
        a = load(CE / shift / f"cdpa_center_{shift}_s{s}.json")
        b = load(AE / shift / f"cdpa_{shift}_s{s}.json")
        if a is None or b is None: continue
        av = CENSOR if a.get("ntge_stable") is None else float(a["ntge_stable"])
        bv = CENSOR if b.get("ntge_stable") is None else float(b["ntge_stable"])
        af = CENSOR if a.get("ntge_first") is None else float(a["ntge_first"])
        bf = CENSOR if b.get("ntge_first") is None else float(b["ntge_first"])
        diffs.append((s, av - bv, af - bf, av, bv))
    ds = [d[1] for d in diffs]
    m, sd = agg(ds)
    t = m / (sd / math.sqrt(len(ds))) if sd > 0 else float("nan")
    print(f"{shift}: diffs(stable)={[f's{s}:{d:+.0f}' for s, d, _, _, _ in diffs]} mean={m:+.0f} sd={sd:.0f} t={t:+.2f} n={len(ds)}")
    print(f"           diffs(first) ={[f's{s}:{d:+.0f}' for s, _, d, _, _ in diffs]}")
    print(f"           per-seed center/base stable = {[(s, int(a), int(b)) for s, _, _, a, b in diffs]}")

(D / "results_center" / "summary_center_3seed.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("\nwrote summary_center_3seed.json")
