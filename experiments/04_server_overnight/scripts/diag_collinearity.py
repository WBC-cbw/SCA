#!/usr/bin/env python3
"""诊断：fc2 特征的几何（样本级与类原型级余弦），判定「类原型对齐」是否有信息量。

对每个 ckpt 计算：
  sample_cos_{src,tgt}               2000 条样本两两余弦均值（原始 ReLU 特征）
  sample_cos_centered_{src,tgt}      去全局均值后同样统计
  proto_cos_src / proto_cos_tgt      256 个类原型两两余弦均值
  proto_cos_src_centered             类原型去全局均值后两两余弦均值
  cross_proto_cos_{raw,centered}     源/目标同类原型（真实标签）的逐类余弦均值
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

A3 = Path("/data/ai4sci4/uda_sca_2026/repo/experiments/01_member_a_baselines/"
          "a_e3_cdpa_or_adabn/scripts")
sys.path.insert(0, str(A3))
from cdpa_common import CDPANet, load_domain_data  # noqa: E402

SHIFT_FILES = {
    "desync50": "D:/sca_project/ASCAD_data/ASCAD_desync50.h5",
    "desync100": "D:/sca_project/ASCAD_data/ASCAD_desync100.h5",
}


def mean_offdiag_cos(x):
    x = F.normalize(x, dim=1)
    c = x @ x.T
    n = c.shape[0]
    return float((c.sum() - c.diagonal().sum()) / (n * (n - 1)))


@torch.no_grad()
def feats(model, x, dev, bs=1000):
    out = []
    for s in range(0, len(x), bs):
        xb = torch.from_numpy(x[s:s + bs]).to(dev)
        out.append(model.representations(xb)["fc2"])
    return torch.cat(out, 0)


@torch.no_grad()
def protos(model, x, y, dev, bs=1000, n_classes=256):
    mu = torch.zeros(n_classes, 4096, device=dev)
    cnt = torch.zeros(n_classes, device=dev)
    for s in range(0, len(x), bs):
        xb = torch.from_numpy(x[s:s + bs]).to(dev)
        f = F.normalize(model.representations(xb)["fc2"], dim=1)
        yb = torch.from_numpy(y[s:s + bs]).to(dev)
        mu.index_add_(0, yb, f)
        cnt.index_add_(0, yb, torch.ones_like(yb, dtype=torch.float32))
    return mu / cnt.clamp_min(1).unsqueeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--n-source", type=int, default=20000)
    ap.add_argument("--n-proto", type=int, default=45000)
    ap.add_argument("--n-target-proto", type=int, default=15000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    recs = []
    for cp in args.ckpt:
        cp = Path(cp)
        run = cp.parent.name
        shift = "desync50" if "desync50" in run else "desync100"
        data = load_domain_data("D:/sca_project/ASCAD_data/ASCAD.h5", SHIFT_FILES[shift],
                                n_source_train=45000, n_target_adapt=45000)
        model = CDPANet(num_classes=256).to(dev)
        sd = torch.load(str(cp), map_location=dev, weights_only=False)
        model.load_state_dict(sd["model"])
        model.eval()
        xs, ys = data["source_train_x"][:args.n_proto], data["source_train_y"][:args.n_proto]
        xv = data["source_val_x"][:2000]
        xt = data["target_adapt_x"][:args.n_target_proto]
        import h5py
        with h5py.File(SHIFT_FILES[shift], "r") as f:
            yt = f["Profiling_traces/labels"][:args.n_target_proto].astype(np.int64)
        fs = feats(model, xv, dev)
        ft = feats(model, xt[:2000], dev)
        rec = {"run": run, "shift": shift,
               "sample_cos_src": mean_offdiag_cos(fs),
               "sample_cos_tgt": mean_offdiag_cos(ft),
               "sample_cos_src_centered": mean_offdiag_cos(fs - fs.mean(0, keepdim=True)),
               "sample_cos_tgt_centered": mean_offdiag_cos(ft - ft.mean(0, keepdim=True))}
        mu_s = protos(model, xs, ys, dev)
        mu_t = protos(model, xt, yt, dev)
        rec["proto_cos_src"] = mean_offdiag_cos(mu_s)
        rec["proto_cos_tgt"] = mean_offdiag_cos(mu_t)
        rec["proto_cos_src_centered"] = mean_offdiag_cos(mu_s - mu_s.mean(0, keepdim=True))
        cos_raw = F.cosine_similarity(F.normalize(mu_s, dim=1), F.normalize(mu_t, dim=1)).mean()
        cs = mu_s - mu_s.mean(0, keepdim=True)
        ct = mu_t - mu_t.mean(0, keepdim=True)
        cos_cen = F.cosine_similarity(F.normalize(cs, dim=1), F.normalize(ct, dim=1)).mean()
        rec["cross_proto_cos_raw"] = float(cos_raw)
        rec["cross_proto_cos_centered"] = float(cos_cen)
        recs.append(rec)
        print(json.dumps(rec), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"runs": recs}, indent=1, ensure_ascii=False),
                                  encoding="utf-8")
        print("[diag] wrote", args.out)


if __name__ == "__main__":
    main()
