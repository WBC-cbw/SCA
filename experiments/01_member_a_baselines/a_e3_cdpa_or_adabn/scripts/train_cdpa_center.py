#!/usr/bin/env python3
"""Center-CMMD：在「去公共分量」的残差空间里做类原型软对齐（P-CMMD 的几何修正版）。

与 train_cdpa_cw.py（P-CMMD）的唯一差别：类原型在对齐前先减去 256 个源类原型的
平均方向（公共分量）。8.1.15-2 的几何诊断显示，原始空间里 256 个类原型两两余弦
0.977（几乎共线），类条件项因此退化成「拉向源域全局均值」，与全局 MMD 冲突；
去公共分量后类间余弦约 -0.004（正交）、同类跨域余弦 0.309/0.185，类条件项才有
独立作用空间。本次实验只验证「残差空间是否值得对齐」这一件事。

--- 以下为原 P-CMMD 说明（协议不变）---
P-CMMD（prototype / class-wise MMD）：CDPA-MMD + 类原型软对齐。

动机：A-E3 的 CDPA-MMD 在 desync50 上 3/3 稳定（NTGE 5700），但在 desync100 上
只 1/3 稳定；B-E3 显示对抗路线的目标域预测严重坍缩且过度自信。desync 是时间轴
平移，全局 MMD 只对齐边缘分布，不约束类条件结构。这里加一项「类原型对齐」：
  - 源类原型 μ_c^S = mean_{i∈S_c} F(x_i)，F 取 fc2（4096 维，ReLU 后）
  - 目标软分配 Q 用 Sinkhorn（行/列都归一，均匀类先验，因明文字节均匀→256 类等概）
  - L_proto = mean_j Σ_c Q_jc · ||f_j − μ_c^S||² / dim
  - 总损失 L = CE(source) + λ_mmd Σ_l MMD_l + β(t)·L_proto，β(t)=β·min(1, epoch/warm)
Sinkhorn 而非硬伪标签：源模型目标域 acc≈0.4%（随机 0.39%），硬标签几乎全错；
且均衡约束天然防「塌到单类」。Q 与 μ 每个 proto_every 个 epoch 用当前模型重算（子集）。

协议与 A-E3 完全相同（数据划分、RMSprop 1e-5、batch 200、75 epoch、B-E1 初始化）。

oracle 模式（--oracle-class-labels）：仅用于「上限判定」实验。类原型项的目标侧分配 Q
改用 target_adapt 的真实标签 one-hot（CE 仍然只用源域标签），人为给出理想伪标签，
用来判断「类条件对齐本身」是否还有 headroom。该模式的结果单独标注为 oracle，
不得进入主结果表。

诊断（每个 epoch 记录，真实标签只统计、不参与训练）：
  - pseudo_acc：Q.argmax 与真实标签的一致率（oracle 模式恒为 1.0）
  - inter_class_cos：256 个源类原型两两余弦相似度均值（单调上升 ⇒ 原型在合并）
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn

import torch.nn.functional as F

from cdpa_common import (B_E1_MODELS, CDPANet, MMD_LAYERS_DEFAULT, ROOT,
                         accuracy, count_params, load_b_e1_init, load_domain_data,
                         predict_probs, save_json, seed_everything)

HERE = Path(__file__).resolve().parents[1]
SHIFT_FILES = {
    "desync50": "D:/sca_project/ASCAD_data/ASCAD_desync50.h5",
    "desync100": "D:/sca_project/ASCAD_data/ASCAD_desync100.h5",
}


def ge_curve(probs, plaintext, key, byte, step=100):
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location(
        "ev", str(ROOT / "experiments/cdan-sca-diagnosis/scripts/evaluate_ascad.py"))
    ev = module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev.ranks(probs, plaintext, key, byte, step)


@torch.no_grad()
def sinkhorn_log(logits, tau=0.1, iters=30):
    """均匀先验的 Sinkhorn：返回 (n, C) 的行归一软分配 Q（每行和为 1）。"""
    n, c = logits.shape
    logK = logits / tau
    log_r = torch.full((n, 1), -np.log(n), device=logits.device)
    log_c = torch.full((1, c), -np.log(c), device=logits.device)
    u = torch.zeros_like(log_r)
    v = torch.zeros_like(log_c)
    for _ in range(iters):
        u = log_r - torch.logsumexp(logK + v, dim=1, keepdim=True)
        v = log_c - torch.logsumexp(logK + u, dim=0, keepdim=True)
    P = torch.exp(logK + u + v)
    return P / P.sum(dim=1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def compute_prototypes(model, xs, ys, xt, yt, layer, subset_src, subset_tgt, tau, iters,
                       oracle=False, num_classes=256):
    """源类原型（detached）+ 目标软分配 + 目标软原型 + 诊断量。

    subset_src 只截断源侧（算 μ 用）；subset_tgt=0 表示用全部 target_adapt，
    因为每个 batch 的下标都指向完整的 target 数组，Q 必须逐行对齐。

    oracle=True 时目标侧 Q 用真实标签 one-hot（只给类原型项用，CE 不变），
    返回的 pseudo_acc 恒为 1.0；否则 Q 由 Sinkhorn 给出，pseudo_acc 为
    「Q.argmax 与真实标签的一致率」——真实标签在这里只统计、不回传梯度。
    """
    n_s = min(subset_src, len(xs))
    n_t = len(xt) if not subset_tgt else min(subset_tgt, len(xt))
    dev = next(model.parameters()).device
    mu = torch.zeros(num_classes, FEAT_DIM[layer], device=dev)
    cnt = torch.zeros(num_classes, device=dev)
    bs = 1000
    for s in range(0, n_s, bs):
        xb = torch.from_numpy(xs[s:s + bs]).to(dev)
        f = F.normalize(model.representations(xb)[layer], dim=1)
        yb = torch.from_numpy(ys[s:s + bs]).to(dev)
        mu.index_add_(0, yb, f)
        cnt.index_add_(0, yb, torch.ones_like(yb, dtype=torch.float32))
    mu = mu / cnt.clamp_min(1).unsqueeze(1)

    if oracle:
        yt_t = torch.from_numpy(yt[:n_t]).to(dev)
        mu_t = torch.zeros_like(mu)
        mass = torch.zeros(num_classes, device=dev)
        for s in range(0, n_t, bs):
            xb = torch.from_numpy(xt[s:s + bs]).to(dev)
            f = F.normalize(model.representations(xb)[layer], dim=1)
            yb = yt_t[s:s + bs]
            mu_t.index_add_(0, yb, f)
            mass.index_add_(0, yb, torch.ones_like(yb, dtype=torch.float32))
        mu_t = mu_t / mass.clamp_min(1).unsqueeze(1)
        Q_all = F.one_hot(yt_t, num_classes).float().cpu()
        return mu, mu_t, Q_all, 0.0, cnt, mass, 1.0

    Q_parts, mu_t_acc, mass = [], torch.zeros_like(mu), torch.zeros(num_classes, device=dev)
    for s in range(0, n_t, bs):
        xb = torch.from_numpy(xt[s:s + bs]).to(dev)
        reps = model.representations(xb)
        logits = model.logits_from_reps(reps)
        Q = sinkhorn_log(logits, tau=tau, iters=iters)
        Q_parts.append(Q.cpu())
        f = F.normalize(reps[layer], dim=1)
        mu_t_acc += Q.T @ f
        mass += Q.sum(0)
    Q_all = torch.cat(Q_parts, 0)
    mu_t = mu_t_acc / mass.clamp_min(1e-9).unsqueeze(1)
    q_ent = float((-(Q_all * torch.log(Q_all.clamp_min(1e-12))).sum(1)).mean())
    pseudo_acc = float((Q_all.argmax(1).numpy() == yt[:n_t]).mean())
    return mu, mu_t, Q_all, q_ent, cnt, mass, pseudo_acc


@torch.no_grad()
def compute_prototypes_centered(model, xs, ys, xt, yt, layer, subset_src, subset_tgt,
                                tau, iters, oracle=False, num_classes=256):
    """Center-CMMD 的原型估计：在「去公共分量」的空间里做类条件对齐。

    与 compute_prototypes 的唯一差别是几何处理（单变量）：
      1. 先按原实现算归一化类原型 mu_s（256 x d）与目标软原型 mu_t；
      2. center = mu_s.mean(0) 即源类原型的平均方向，8.1.15 诊断中类原型两两
         余弦 0.977，说明约 98% 的能量集中在这个公共方向上；
      3. 源/目标原型都减去同一个 center（同一坐标系），得到残差原型；
      4. 残差原型/残差特征都重新单位化（残差只占约 2% 能量，不归一化损失会缩两个
         量级，beta 就不可比了），再算 2-2cos。

    动机（04_server_overnight/README.md §8.1.15-2）：原始空间里类条件项
    ||f - mu_c^S||^2 因为所有 mu_c 共线，退化成了「把目标样本拉向源域全局
    均值」，与全局 MMD 的分布匹配目标互相拆台；去公共分量后类间余弦约 -0.004
    （正交），类条件项才有独立的作用空间。
    """
    mu_s, mu_t, Q_all, q_ent, cnt, mass, pseudo_acc = compute_prototypes(
        model, xs, ys, xt, yt, layer, subset_src, subset_tgt, tau, iters,
        oracle=oracle, num_classes=num_classes)
    mu_s_n = F.normalize(mu_s, dim=1)
    mu_t_n = F.normalize(mu_t, dim=1)
    center = mu_s_n.mean(0, keepdim=True)
    # 残差原型重新单位化：去掉公共分量后能量只剩 2%，若不归一化 d2 会缩到 ~1e-4，
    # beta=0.05 的实际梯度比 P-CMMD 弱两个量级，就不是单变量对照了。
    mu_s_c = F.normalize(mu_s_n - center, dim=1)
    mu_t_c = F.normalize(mu_t_n - center, dim=1)
    return mu_s_c, mu_t_c, center, Q_all, q_ent, cnt, mass, pseudo_acc


FEAT_DIM = {"conv": 10752, "fc1": 4096, "fc2": 4096}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shift", required=True, choices=sorted(SHIFT_FILES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=75)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=200)
    ap.add_argument("--lambda-mmd", type=float, default=0.1)
    ap.add_argument("--mmd-layers", default=",".join(MMD_LAYERS_DEFAULT))
    ap.add_argument("--beta", type=float, default=0.05, help="类原型项的最大权重")
    ap.add_argument("--warm-epochs", type=int, default=12, help="β 线性 warmup 的 epoch 数（0=立即满权重）")
    ap.add_argument("--tau", type=float, default=0.1, help="Sinkhorn 温度")
    ap.add_argument("--sinkhorn-iters", type=int, default=30)
    ap.add_argument("--proto-layer", default="fc2", choices=sorted(FEAT_DIM))
    ap.add_argument("--proto-subset", type=int, default=15000, help="算源类原型用的源样本数")
    ap.add_argument("--proto-target-subset", type=int, default=0,
                    help="目标侧用于 Sinkhorn 的样本数；0=全部 target_adapt（必须覆盖 batch 下标）")
    ap.add_argument("--proto-every", type=int, default=1)
    ap.add_argument("--center", action="store_true",
                    help="Center-CMMD：在去公共分量的残差空间里做类原型对齐（单变量）")
    ap.add_argument("--oracle-class-labels", action="store_true",
                    help="上限判定实验：类原型项的目标侧 Q 用真实标签 one-hot（仅诊断，不进主表）")
    ap.add_argument("--n-adapt", type=int, default=45000)
    ap.add_argument("--n-source-train", type=int, default=45000)
    ap.add_argument("--limit-source", type=int, default=0)
    ap.add_argument("--limit-target", type=int, default=0)
    ap.add_argument("--probe-traces", type=int, default=500)
    ap.add_argument("--probe-every", type=int, default=2)
    ap.add_argument("--attack-acc-every", type=int, default=5)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--out-root", default=str(HERE / "results_cw"))
    ap.add_argument("--models-root", default=str(ROOT / "outputs/models/a_e3_cw"))
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    run = f"cdpa_{'center' if args.center else 'cw'}_{args.shift}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    out_dir = Path(args.out_root) / run
    model_dir = Path(args.models_root) / run
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    init_ckpt = Path(args.init_ckpt) if args.init_ckpt else B_E1_MODELS / f"cnn_s{args.seed}" / "ckpt.pt"
    layers = tuple(s.strip() for s in args.mmd_layers.split(",") if s.strip())

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data = load_domain_data("D:/sca_project/ASCAD_data/ASCAD.h5", SHIFT_FILES[args.shift],
                            n_source_train=args.n_source_train, n_target_adapt=args.n_adapt)
    xs, ys = data["source_train_x"], data["source_train_y"]
    xv, yv = data["source_val_x"], data["source_val_y"]
    xt = data["target_adapt_x"]
    xa, ya = data["attack_x"], data["attack_true_label"]
    with h5py.File(SHIFT_FILES[args.shift], "r") as f:
        yt = f["Profiling_traces/labels"][:args.n_adapt].astype(np.int64)
    if args.limit_source:
        xs, ys = xs[:args.limit_source], ys[:args.limit_source]
        xv, yv = xv[:args.limit_source], yv[:args.limit_source]
    if args.limit_target:
        xt = xt[:args.limit_target]
        yt = yt[:args.limit_target]
    assert len(yt) == len(xt), (len(yt), len(xt))

    model = CDPANet(num_classes=256).to(device)
    load_b_e1_init(model, init_ckpt)
    opt = torch.optim.RMSprop(model.parameters(), lr=args.lr)
    ce = nn.CrossEntropyLoss()
    lam = args.lambda_mmd

    history = {k: [] for k in ("epochs", "cls_loss", "mmd_loss", "proto_loss", "beta",
                               "q_entropy", "q_min_mass", "proto_dist", "pseudo_acc",
                               "inter_class_cos", "val_acc",
                               "attack_acc", "ge_probe", "epoch_seconds")}
    start_epoch = 0
    ckpt_path = model_dir / "ckpt.pt"
    hist_path = out_dir / "history.json"
    if ckpt_path.exists() and hist_path.exists():
        state = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        start_epoch = state["epoch"]
        print(f"[resume] {run} from epoch {start_epoch}", flush=True)

    meta = {
        "run": run, "method": "cdpa_mmd_plus_prototype", "shift": args.shift, "seed": args.seed,
        "epochs_planned": args.epochs, "lr": args.lr, "optimizer": "RMSprop",
        "batch_size": args.batch_size, "lambda_mmd": lam, "mmd_layers": list(layers),
        "beta": args.beta, "warm_epochs": args.warm_epochs, "tau": args.tau,
        "sinkhorn_iters": args.sinkhorn_iters, "proto_layer": args.proto_layer,
        "proto_subset": args.proto_subset,
        "proto_target_subset": args.proto_target_subset or int(len(xt)),
        "proto_every": args.proto_every,
        "oracle_class_labels": bool(args.oracle_class_labels),
        "oracle_role": (("upper-bound diagnostic: target-side Q from true labels; "
                         "CE still source-only; not for the main results table")
                        if args.oracle_class_labels else None),
        "loss": "CE(source) + lambda_mmd*sum_layers MMD + beta(t)*L_proto",
        "l_proto": "mean_j sum_c Q_jc * ||f_j - mu_c^S||^2 / dim（Q = Sinkhorn 均匀先验软分配）",
        "pretrain_stage": "B-E1 Source Only（75 epochs, 官方配方）",
        "n_params_total": count_params(model),
        "source_train": int(len(xs)), "source_val": int(len(xv)),
        "target_adapt": int(len(xt)), "target_attack": int(len(xa)),
        "real_key_byte": int(data["real_key_byte"]),
        "dataset_keys_equal": bool(data["keys_equal"]),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch": torch.__version__,
        "center_cmmd": bool(args.center),
        "center_space": ("residual after removing mean of normalized class prototypes"
                         if args.center else "normalized feature space (P-CMMD)"),
        "protocol_note": ("与 A-E3 CDPA-MMD 同协议，仅新增类原型项（单变量）；"
                          "本次在去公共分量的残差空间计算该原型项。"),
    }
    save_json(out_dir / "run_meta.json", meta)
    print(json.dumps({"start": {"run": run, "beta": args.beta, "tau": args.tau,
                                "proto_layer": args.proto_layer}}), flush=True)

    n, bs, nt = len(xs), args.batch_size, len(xt)
    mu_s = mu_t = None
    Q_all = None
    q_ent = float("nan")
    proto_dist = float("nan")
    pseudo_acc = float("nan")
    inter_cos = float("nan")
    t_start = time.time()
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        t0 = time.time()
        if epoch % max(1, args.proto_every) == 0 or mu_s is None:
            if args.center:
                mu_s, mu_t, center_mean, Q_all, q_ent, cnt, mass, pseudo_acc = \
                    compute_prototypes_centered(
                        model, xs, ys, xt, yt, args.proto_layer, args.proto_subset,
                        args.proto_target_subset, args.tau, args.sinkhorn_iters,
                        oracle=args.oracle_class_labels)
            else:
                mu_s, mu_t, Q_all, q_ent, cnt, mass, pseudo_acc = compute_prototypes(
                    model, xs, ys, xt, yt, args.proto_layer, args.proto_subset,
                    args.proto_target_subset, args.tau, args.sinkhorn_iters,
                    oracle=args.oracle_class_labels)
                mu_s = F.normalize(mu_s, dim=1)
                mu_t = F.normalize(mu_t, dim=1)
                center_mean = None
            proto_dist = float(((mu_s - mu_t) ** 2).mean())
            if center_mean is None:
                cos_mat = mu_s @ mu_s.T
            else:
                _n = F.normalize(mu_s, dim=1)
                cos_mat = _n @ _n.T
            inter_cos = float((cos_mat.sum() - cos_mat.diagonal().sum())
                              / (mu_s.shape[0] * (mu_s.shape[0] - 1)))
        beta_t = args.beta * (1.0 if args.warm_epochs <= 0
                              else min(1.0, epoch / args.warm_epochs))
        perm = np.random.permutation(n)
        tgt_perm = np.random.permutation(nt)
        tgt_ptr = 0
        ep = {"cls": 0.0, "mmd": 0.0, "proto": 0.0, "cnt": 0}
        dim = FEAT_DIM[args.proto_layer]
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            k = len(idx)
            if tgt_ptr + k > nt:
                tgt_perm = np.random.permutation(nt)
                tgt_ptr = 0
            tix = tgt_perm[tgt_ptr:tgt_ptr + k]
            tgt_ptr += k
            xb = torch.from_numpy(xs[idx]).to(device)
            yb = torch.from_numpy(ys[idx]).to(device)
            tb = torch.from_numpy(xt[tix]).to(device)

            logits_s, terms = model.forward_pair(xb, tb, layers)
            mmd = sum(terms.values())
            cls_loss = ce(logits_s, yb)

            reps_t = model.representations(tb)
            ft = F.normalize(reps_t[args.proto_layer], dim=1)
            q = Q_all[tix].to(device)
            if center_mean is not None:
                # 与原型同一坐标系：减公共方向后重新单位化，保持 2-2cos 同尺度
                ft = F.normalize(ft - center_mean, dim=1)
            cos = ft @ mu_s.T
            d2 = 2.0 - 2.0 * cos
            proto_loss = (q * d2).sum(1).mean()

            loss = cls_loss + lam * mmd + beta_t * proto_loss
            opt.zero_grad()
            loss.backward()
            opt.step()

            ep["cls"] += float(cls_loss.item()) * k
            ep["mmd"] += float(mmd.item()) * k
            ep["proto"] += float(proto_loss.item()) * k
            ep["cnt"] += k

        model.eval()
        val_acc = accuracy(model, xv, yv, device=device)
        attack_acc = accuracy(model, xa, ya, device=device) if (
            epoch % args.attack_acc_every == 0 or epoch == args.epochs) else None
        probe_rank = None
        if epoch % args.probe_every == 0 or epoch == args.epochs:
            probs = predict_probs(model, xa[:args.probe_traces], device=device)
            curve = ge_curve(probs, data["attack_plaintext"][:args.probe_traces],
                             data["attack_key"], 2, step=100)
            probe_rank = curve[-1][1] if curve else None
        sec = time.time() - t0
        history["epochs"].append(epoch)
        history["cls_loss"].append(ep["cls"] / ep["cnt"])
        history["mmd_loss"].append(ep["mmd"] / ep["cnt"])
        history["proto_loss"].append(ep["proto"] / ep["cnt"])
        history["beta"].append(beta_t)
        history["q_entropy"].append(q_ent)
        history["q_min_mass"].append(float(Q_all.sum(0).min()) if Q_all is not None else None)
        history["proto_dist"].append(proto_dist)
        history["pseudo_acc"].append(pseudo_acc)
        history["inter_class_cos"].append(inter_cos)
        history["val_acc"].append(float(val_acc))
        history["attack_acc"].append(None if attack_acc is None else float(attack_acc))
        history["ge_probe"].append(probe_rank)
        history["epoch_seconds"].append(sec)
        save_json(hist_path, history)
        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                        "epoch": epoch, "history": history}, str(ckpt_path))
        print(json.dumps({"epoch": epoch, "cls": round(history["cls_loss"][-1], 4),
                          "mmd": round(history["mmd_loss"][-1], 6),
                          "proto": round(history["proto_loss"][-1], 6),
                          "beta": round(beta_t, 4), "q_ent": round(q_ent, 3),
                          "proto_dist": round(proto_dist, 5),
                          "pseudo_acc": round(pseudo_acc, 4),
                          "inter_cos": round(inter_cos, 4),
                          "val_acc": round(float(val_acc), 4),
                          "ge_probe": probe_rank, "sec": round(sec, 1)}), flush=True)

    probs = predict_probs(model, xa, device=device)
    np.save(str(out_dir / "predictions_attack.npy"), probs)
    final_attack_acc = float((probs.argmax(1) == ya).mean())
    # 逐类诊断：源/目标软原型距离、类质量、Q 每类样本数
    per_class = {
        "center_cmmd": bool(args.center),
        "center_norm": (None if center_mean is None else float(center_mean.norm())),
        "dist2_per_class": [float(x) for x in ((mu_s - mu_t) ** 2).mean(1).cpu()],
        "mass_per_class": [float(x) for x in Q_all.sum(0).cpu()],
        "proto_dist_mean": float(((mu_s - mu_t) ** 2).mean()),
        "q_entropy_mean": q_ent,
        "pseudo_acc": pseudo_acc,
        "inter_class_cos": inter_cos,
        "oracle_class_labels": bool(args.oracle_class_labels),
    }
    save_json(out_dir / "proto_diag.json", per_class)
    meta.update({
        "epochs_done": history["epochs"][-1],
        "train_seconds": float(sum(history["epoch_seconds"])),
        "sec_per_epoch_mean": float(np.mean(history["epoch_seconds"])),
        "final_val_acc": history["val_acc"][-1],
        "final_attack_acc": final_attack_acc,
        "final_proto_loss": history["proto_loss"][-1],
        "max_memory_allocated_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if device == "cuda" else None,
        "predictions_file": str(out_dir / "predictions_attack.npy"),
        "ckpt_file": str(ckpt_path),
    })
    save_json(out_dir / "run_meta.json", meta)
    print(json.dumps({"done": run, "sec": round(time.time() - t_start, 1),
                      "attack_acc": round(final_attack_acc, 4)}), flush=True)


if __name__ == "__main__":
    main()
