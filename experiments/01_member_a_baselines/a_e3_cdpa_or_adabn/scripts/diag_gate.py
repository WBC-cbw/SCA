#!/usr/bin/env python3
"""门控可行性诊断：目标域伪标签 + 平移一致性门控能筛出多少「对的」样本？

动机（用户要求把 Center-CMMD 的 oracle 换成可部署版本）：类条件对齐需要目标侧
的类别分配。Sinkhorn 软分配不需要标签但会被噪声主导；另一条路是「伪标签 +
一致性门控」——对同一目标 batch 做多次随机平移，只有「多次预测一致且高置信」
的样本才参与类条件项。本脚本在**不训练**的前提下先回答一个先决问题：

  在 desync50/100 的 target_adapt 上，这种门控筛出的样本有多少、准确率多少？

如果门控样本的准确率仍接近随机（1/256=0.39%），那么伪标签路线在原理上就不成立，
训练脚本里的类条件项只会注入噪声——这个结论必须在跑 75 epoch 之前拿到。

做法：加载已训练好的 checkpoint（A-E3 base CDPA-MMD 或 A-E3 center），对 target_adapt
前 N 条做 K 次独立随机平移（±max_shift），得到 K 组预测；统计
  - 各视图单独准确率 / 平均置信度
  - K 视图 argmax 全一致的比例，以及「平均概率」argmax 的准确率（TTA 上界）
  - 门控（全一致 & 平均置信>=tau）筛选后的样本数 / 占比 / 真实准确率
真实标签只用于统计，不参与任何训练或筛选。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from cdpa_common import CDPANet, ROOT, load_domain_data, seed_everything

HERE = Path(__file__).resolve().parents[1]
SHIFT_FILES = {
    "desync50": "D:/sca_project/ASCAD_data/ASCAD_desync50.h5",
    "desync100": "D:/sca_project/ASCAD_data/ASCAD_desync100.h5",
}
TAUS = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]


def shift_batch(x, max_shift, mode="zero"):
    b, _, length = x.shape
    shifts = torch.randint(-max_shift, max_shift + 1, (b,), device=x.device)
    idx = torch.arange(length, device=x.device).unsqueeze(0) - shifts.unsqueeze(1)
    if mode == "edge":
        return x.gather(2, idx.clamp(0, length - 1).unsqueeze(1)), shifts
    valid = ((idx >= 0) & (idx < length)).unsqueeze(1).to(x.dtype)
    return x.gather(2, idx.clamp(0, length - 1).unsqueeze(1)) * valid, shifts


@torch.no_grad()
def probs_of(model, x, device, batch=1000):
    out = []
    for s in range(0, len(x), batch):
        xb = torch.from_numpy(x[s:s + batch]).to(device)
        out.append(F.softmax(model(xb), dim=1))
    return torch.cat(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint 文件（state['model']）")
    ap.add_argument("--shift", required=True, choices=sorted(SHIFT_FILES))
    ap.add_argument("--n", type=int, default=5000, help="target_adapt 前 N 条")
    ap.add_argument("--views", type=int, default=5, help="随机平移视图数 K")
    ap.add_argument("--max-shift", type=int, default=100)
    ap.add_argument("--mode", default="zero", choices=["zero", "edge"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="", help="输出 json 路径（默认 results_center/gate_diag/）")
    args = ap.parse_args()

    seed_everything(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_domain_data("D:/sca_project/ASCAD_data/ASCAD.h5", SHIFT_FILES[args.shift],
                            n_source_train=1000, n_target_adapt=args.n)
    xt = data["target_adapt_x"]
    with h5py.File(SHIFT_FILES[args.shift], "r") as f:
        yt = f["Profiling_traces/labels"][:len(xt)].astype(np.int64)

    model = CDPANet(num_classes=256).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    # 源域参照：门控机制本身是否有效（源域模型准确率高，理应筛出高准确率样本）
    xs_ref = data["source_train_x"][:2000]
    ys_ref = data["source_train_y"][:2000]
    p_src = probs_of(model, xs_ref, device).cpu()
    acc_src = float((p_src.argmax(1).numpy() == ys_ref).mean())

    probs = []
    shifts_all = []
    for k in range(args.views):
        xb = torch.from_numpy(xt).to(device)
        xa, sh = shift_batch(xb, args.max_shift, args.mode)
        p = probs_of(model, xa.cpu().numpy(), device)
        probs.append(p)
        shifts_all.append(sh.cpu().numpy())
    P = torch.stack(probs, 0).cpu()        # (K, n, 256)
    am = P.argmax(2)                       # (K, n)
    conf = P.max(2).values                 # (K, n)
    mean_conf = conf.mean(0)               # (n,)
    all_same = bool(True) if args.views == 1 else (am == am[0:1]).all(0)  # (n,)
    yt_t = torch.from_numpy(yt)

    def stats(mask):
        k = int(mask.sum())
        if k == 0:
            return {"n": 0, "frac": 0.0, "acc": None}
        pred = am[0][mask]
        return {"n": k, "frac": float(k / len(yt)),
                "acc": float((pred == yt_t[mask]).float().mean())}

    # 视图一致性：argmax 相同率（相对视图 0）与「众数一致率」
    agree_rates = [float((am[k] == am[0]).float().mean()) for k in range(1, args.views)]
    # 平均概率（TTA）的准确率——门控样本可能用 TTA 更好
    P_mean = P.mean(0)
    acc_tta = float((P_mean.argmax(1) == yt_t).float().mean())
    conf_tta = P_mean.max(1).values
    acc_single = float((am[0] == yt_t).float().mean())
    conf_single = float(conf[0].mean())

    sweep = []
    for tau in TAUS:
        for name, c in (("mean_conf", mean_conf), ("tta_conf", conf_tta)):
            for use_all_same in (True, False):
                mask = (c >= tau)
                if use_all_same and args.views > 1:
                    mask = mask & all_same
                s = stats(mask)
                sweep.append({"tau": tau, "conf": name, "require_all_same": bool(use_all_same),
                              **s})

    out = {
        "ckpt": str(args.ckpt), "shift": args.shift, "n": int(len(yt)),
        "views": args.views, "max_shift": args.max_shift, "mode": args.mode,
        "random_guess_acc": 1.0 / 256,
        "source_ref_acc": acc_src,
        "single_view_acc": acc_single, "single_view_mean_conf": conf_single,
        "all_same_frac_restricted": None,
        "agreement_rates_vs_first": agree_rates,
        "tta_acc": acc_tta, "tta_mean_max_prob": float(conf_tta.mean()),
        "all_same": stats(all_same) if args.views > 1 else None,
        "per_view_acc": [float((am[k] == yt_t).float().mean()) for k in range(args.views)],
        "per_view_conf": [float(conf[k].mean()) for k in range(args.views)],
        "n_shifts_mean_abs": float(np.mean([np.abs(s).mean() for s in shifts_all])),
        "sweep": sweep,
    }
    print(json.dumps(out, indent=2))

    out_path = Path(args.out) if args.out else (
        HERE / "results_center" / "gate_diag" /
        f"gate_{args.shift}_{Path(args.ckpt).parent.name}{('_' + args.tag) if args.tag else ''}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[written] {out_path}", flush=True)


if __name__ == "__main__":
    main()
