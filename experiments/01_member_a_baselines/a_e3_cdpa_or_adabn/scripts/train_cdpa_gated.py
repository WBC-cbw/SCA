#!/usr/bin/env python3
"""Gated Center-CMMD：把 Center-CMMD 的 oracle 换成可部署的「伪标签 + 一致性门控」，
并与平移增广串联。

动机（A-E3 §8.1.14 的 5 seed 结论）：Center-CMMD 去掉公共分量后，d50 stable NTGE
从 5720 降到 4320（p=0.054），但它的目标侧类别分配用的是 oracle 真标签，不可部署。
本实验回答：把 oracle 换成「伪标签 + 平移一致性门控」后还剩多少收益。

方法（与 Center-CMMD 的差别只有目标侧分配来源）：
  1. 源域 batch 做 [-S,+S] 随机整数平移（与 P345 CDPA-MMD+aug 同配方，ramp warmup）；
  2. 目标域同一 batch 再做两次**独立的**随机平移，得到两个视图；两视图 argmax 一致
     且平均置信度 >= tau_gate 的样本才通过门控 g_j；
  3. 伪标签 c_j = argmax(p1+p2)，只对 g_j=1 的样本算类条件项：
     L_proto = mean_j g_j * (2 - 2 cos(f_c_j, mu_c^{c_j}))
     其中 f_c = normalize(normalize(f) - center)，mu_c 为去公共分量后的源类原型；
  4. 总损失 = CE(源增广) + lambda_mmd * sum_layers MMD + beta(t) * L_proto。

统计口径（真实标签只用于诊断，不参与训练或筛选）：
  gate_frac    通过门控的样本比例
  gated_acc    门控样本的真实类别准确率
  gate_mask_acc 门控 argmax 与真实标签的一致率（= gated_acc）
  all_acc      未门控全部样本的伪标签准确率
  gate_top1_share 门控样本的预测类集中度（诊断坍缩）
  center_norm / inter_class_cos  去公共分量空间几何

--- 原 Center-CMMD 说明（协议不变）---
与 train_cdpa_cw.py（P-CMMD）的唯一差别是几何处理：类原型在对齐前先减去 256 个源类
原型的平均方向（公共分量）。8.1.15-2 的几何诊断显示，原始空间里 256 个类原型两两
余弦 0.977（几乎共线），类条件项因此退化成「拉向源域全局均值」，与全局 MMD 冲突；
去公共分量后类间余弦约 -0.004（正交）、同类跨域余弦 0.309/0.185，类条件项才有
独立作用空间。

协议与 A-E3 完全相同（数据划分、RMSprop 1e-5、batch 200、75 epoch、B-E1 初始化）。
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
from train_cdpa import shift_augment

HERE = Path(__file__).resolve().parents[1]
SHIFT_FILES = {
    "desync50": "D:/sca_project/ASCAD_data/ASCAD_desync50.h5",
    "desync100": "D:/sca_project/ASCAD_data/ASCAD_desync100.h5",
}
FEAT_DIM = {"conv": 10752, "fc1": 4096, "fc2": 4096}


def ge_curve(probs, plaintext, key, byte, step=100):
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location(
        "ev", str(ROOT / "experiments/cdan-sca-diagnosis/scripts/evaluate_ascad.py"))
    ev = module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev.ranks(probs, plaintext, key, byte, step)


@torch.no_grad()
def sinkhorn_log(logits, tau=0.1, iters=30):
    """均匀先验的 Sinkhorn：返回 (n, C) 的行归一软分配 Q。"""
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
def compute_source_prototypes(model, xs, ys, layer, subset_src, num_classes=256):
    """只算源类原型及其去公共分量版本（不需要目标侧，因此比 Center-CMMD 的原型
    估计便宜得多：不跑 Sinkhorn、不扫 target_adapt）。

    返回 (mu_c, center, inter_cos)：
      mu_c       (256, d) 去公共分量后重新单位化的源类原型
      center     (1, d)   归一化类原型的平均方向（公共分量）
      inter_cos  去公共分量后类原型两两余弦均值（诊断原型是否仍在合并）
    """
    dev = next(model.parameters()).device
    n_s = min(subset_src, len(xs))
    mu = torch.zeros(num_classes, FEAT_DIM[layer], device=dev)
    cnt = torch.zeros(num_classes, device=dev)
    for s in range(0, n_s, 1000):
        xb = torch.from_numpy(xs[s:s + 1000]).to(dev)
        f = F.normalize(model.representations(xb)[layer], dim=1)
        yb = torch.from_numpy(ys[s:s + 1000]).to(dev)
        mu.index_add_(0, yb, f)
        cnt.index_add_(0, yb, torch.ones_like(yb, dtype=torch.float32))
    mu = mu / cnt.clamp_min(1).unsqueeze(1)
    mu_n = F.normalize(mu, dim=1)
    center = mu_n.mean(0, keepdim=True)
    mu_c = F.normalize(mu_n - center, dim=1)
    cos = mu_c @ mu_c.T
    inter = float((cos.sum() - cos.diagonal().sum()) / (num_classes * (num_classes - 1)))
    return mu_c, center, inter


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
    ap.add_argument("--warm-epochs", type=int, default=12, help="β 线性 warmup 的 epoch 数")
    ap.add_argument("--tau", type=float, default=0.1, help="sinkhorn 分配模式的温度")
    ap.add_argument("--tau-gate", type=float, default=0.9, help="一致性门控的置信度阈值")
    ap.add_argument("--gate-shift", type=int, default=0, help="门控两视图的平移幅度；0=沿用 shift-aug-max")
    ap.add_argument("--oracle", action="store_true", help="用 target_adapt 真标签替代伪标签（上界对照，不可部署）")
    ap.add_argument("--assign", default="hard", choices=["hard", "sinkhorn"],
                    help="hard=伪标签 argmax；sinkhorn=均衡软分配（对照）")
    ap.add_argument("--sinkhorn-iters", type=int, default=30)
    ap.add_argument("--proto-layer", default="fc2", choices=sorted(FEAT_DIM))
    ap.add_argument("--proto-subset", type=int, default=15000, help="算源类原型用的源样本数")
    ap.add_argument("--proto-every", type=int, default=1)
    # 平移增广（与 P345 CDPA-MMD+aug 完全同配方）
    ap.add_argument("--shift-aug-max", type=int, default=100)
    ap.add_argument("--shift-aug-warmup", type=int, default=15)
    ap.add_argument("--shift-aug-frac", type=float, default=1.0)
    ap.add_argument("--shift-aug-mode", default="zero", choices=["zero", "edge"])
    ap.add_argument("--n-adapt", type=int, default=45000)
    ap.add_argument("--n-source-train", type=int, default=45000)
    ap.add_argument("--limit-source", type=int, default=0)
    ap.add_argument("--limit-target", type=int, default=0)
    ap.add_argument("--probe-traces", type=int, default=500)
    ap.add_argument("--probe-every", type=int, default=2)
    ap.add_argument("--attack-acc-every", type=int, default=5)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--out-root", default=str(HERE / "results_gated"))
    ap.add_argument("--models-root", default=str(ROOT / "outputs/models/a_e3_gated"))
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    run = (f"cdpa_gated_{'hard' if args.assign == 'hard' else 'sk'}_{args.shift}_s{args.seed}"
           + (f"_{args.tag}" if args.tag else ""))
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
                               "gate_frac", "gate_n", "gated_acc", "all_pseudo_acc",
                               "gate_top1_share", "gate_class_entropy",
                               "inter_class_cos", "center_norm", "val_acc",
                               "attack_acc", "ge_probe", "epoch_seconds",
                               "shift_aug_effective")}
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
        "run": run, "method": "cdpa_mmd_plus_gated_center_prototype",
        "shift": args.shift, "seed": args.seed, "epochs_planned": args.epochs,
        "lr": args.lr, "optimizer": "RMSprop", "batch_size": args.batch_size,
        "lambda_mmd": lam, "mmd_layers": list(layers),
        "beta": args.beta, "warm_epochs": args.warm_epochs,
        "assign": args.assign, "tau_gate": args.tau_gate, "gate_shift": args.gate_shift, "oracle": bool(args.oracle), "tau": args.tau,
        "proto_layer": args.proto_layer, "proto_subset": args.proto_subset,
        "proto_every": args.proto_every,
        "shift_aug_max": args.shift_aug_max,
        "shift_aug_warmup": args.shift_aug_warmup,
        "shift_aug_frac": args.shift_aug_frac,
        "shift_aug_mode": args.shift_aug_mode,
        "shift_aug_note": ("源域 batch 做 [-S,+S] 随机整数平移（warmup ramp，frac=1.0），"
                           "与 P345 CDPA-MMD+aug100w15 同配方；目标域训练输入不增广，"
                           "只用两个额外平移视图做一致性门控"),
        "loss": "CE(source aug) + lambda_mmd*sum_layers MMD + beta(t)*L_proto_gated",
        "l_proto": ("mean_j g_j * (2 - 2 cos(f_c_j, mu_c^{c_j}))，"
                    "f_c=normalize(normalize(f)-center)，mu_c 为去公共分量源类原型"),
        "gate": "argmax(p1)==argmax(p2) and (max(p1)+max(p2))/2 >= tau_gate",
        "pretrain_stage": "B-E1 Source Only（75 epochs, 官方配方）",
        "n_params_total": count_params(model),
        "source_train": int(len(xs)), "source_val": int(len(xv)),
        "target_adapt": int(len(xt)), "target_attack": int(len(xa)),
        "real_key_byte": int(data["real_key_byte"]),
        "dataset_keys_equal": bool(data["keys_equal"]),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch": torch.__version__,
        "oracle_class_labels": False,
        "protocol_note": ("与 A-E3 Center-CMMD 同协议（同划分、同 lr/batch/epochs、同初始化）；"
                          "唯一差别是目标侧类别分配从 oracle 换成伪标签+一致性门控，"
                          "并叠加 P345 同配方的源域平移增广。"),
    }
    save_json(out_dir / "run_meta.json", meta)
    print(json.dumps({"start": {"run": run, "beta": args.beta, "tau_gate": args.tau_gate,
                                "aug": args.shift_aug_max}}), flush=True)

    n, bs, nt = len(xs), args.batch_size, len(xt)
    mu_c = center = None
    inter_cos = float("nan")
    t_start = time.time()
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        t0 = time.time()
        if epoch % max(1, args.proto_every) == 0 or mu_c is None:
            mu_c, center, inter_cos = compute_source_prototypes(
                model, xs, ys, args.proto_layer, args.proto_subset)
        # 增广 ramp（与 train_cdpa.py 一致）
        if args.shift_aug_max > 0:
            ramp = 1.0 if args.shift_aug_warmup <= 0 else min(1.0, epoch / args.shift_aug_warmup)
            aug_max_eff = int(round(args.shift_aug_max * ramp))
        else:
            aug_max_eff = 0
        beta_t = args.beta * (1.0 if args.warm_epochs <= 0
                              else min(1.0, epoch / args.warm_epochs))
        perm = np.random.permutation(n)
        tgt_perm = np.random.permutation(nt)
        tgt_ptr = 0
        ep = {"cls": 0.0, "mmd": 0.0, "proto": 0.0, "cnt": 0,
              "gate_n": 0, "gate_correct": 0, "all_correct": 0, "n_tot": 0,
              "gate_top1": None, "gate_counts": None}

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
            yt_b = torch.from_numpy(yt[tix]).to(device)

            if aug_max_eff > 0:
                xb, _ = shift_augment(xb, aug_max_eff, args.shift_aug_mode,
                                      args.shift_aug_frac, return_mask=True)

            logits_s, terms = model.forward_pair(xb, tb, layers)
            mmd = sum(terms.values())
            cls_loss = ce(logits_s, yb)

            # --- 目标域伪标签 + 双视图一致性门控（不参与梯度） ---
            with torch.no_grad():
                gmax = args.gate_shift if args.gate_shift > 0 else args.shift_aug_max
                t1 = shift_augment(tb, gmax, "zero")
                t2 = shift_augment(tb, gmax, "zero")
                p1 = F.softmax(model(t1), dim=1)
                p2 = F.softmax(model(t2), dim=1)
                conf_avg = 0.5 * (p1.max(1).values + p2.max(1).values)
                p_avg = 0.5 * (p1 + p2)
                if args.oracle:
                    gate = torch.ones_like(yt_b, dtype=torch.bool)
                    c_pseudo = yt_b
                else:
                    same = (p1.argmax(1) == p2.argmax(1))
                    gate = same & (conf_avg >= args.tau_gate)
                    c_pseudo = p_avg.argmax(1)
                if args.assign == "sinkhorn":
                    q = sinkhorn_log(torch.log(p_avg.clamp_min(1e-12)),
                                     tau=args.tau, iters=args.sinkhorn_iters)
                else:
                    q = None
                g = gate.float()
                gate_n = int(gate.sum())
                gated_correct = int((c_pseudo[gate] == yt_b[gate]).sum()) if gate_n else 0
                all_correct = int((c_pseudo == yt_b).sum())

            # --- 类条件项（带梯度，用原始目标输入的特征，与原型同分布） ---
            ft = F.normalize(model.representations(tb)[args.proto_layer], dim=1)
            ft_c = F.normalize(ft - center, dim=1)
            if args.assign == "sinkhorn":
                d2 = 2.0 - 2.0 * (ft_c @ mu_c.T)          # (k, 256)
                num = (q * d2).sum(1)                      # (k,)
                denom = torch.ones(k, device=device)
            else:
                d2 = 2.0 - 2.0 * (ft_c * mu_c[c_pseudo]).sum(1)
                num = g * d2
                denom = g
            proto_loss = (num.sum() / denom.sum().clamp_min(1.0)) if denom.sum() > 0 \
                else torch.zeros((), device=device)

            loss = cls_loss + lam * mmd + beta_t * proto_loss
            opt.zero_grad()
            loss.backward()
            opt.step()

            ep["cls"] += float(cls_loss.item()) * k
            ep["mmd"] += float(mmd.item()) * k
            ep["proto"] += float(proto_loss.item()) * k
            ep["cnt"] += k
            ep["gate_n"] += gate_n
            ep["gate_correct"] += gated_correct
            ep["all_correct"] += all_correct
            ep["n_tot"] += k
            if gate_n:
                cnts = torch.bincount(c_pseudo[gate], minlength=256).float()
                ep["gate_counts"] = cnts if ep["gate_counts"] is None else ep["gate_counts"] + cnts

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

        gate_frac = ep["gate_n"] / max(1, ep["n_tot"])
        gated_acc = ep["gate_correct"] / ep["gate_n"] if ep["gate_n"] else None
        all_pseudo_acc = ep["all_correct"] / max(1, ep["n_tot"])
        if ep["gate_counts"] is not None:
            gc = ep["gate_counts"]
            gate_top1 = float(gc.max() / gc.sum())
            gp = gc / gc.sum().clamp_min(1)
            gate_ent = float(-(gp * torch.log(gp.clamp_min(1e-12))).sum())
        else:
            gate_top1, gate_ent = None, None

        sec = time.time() - t0
        history["epochs"].append(epoch)
        history["cls_loss"].append(ep["cls"] / ep["cnt"])
        history["mmd_loss"].append(ep["mmd"] / ep["cnt"])
        history["proto_loss"].append(ep["proto"] / ep["cnt"])
        history["beta"].append(beta_t)
        history["gate_frac"].append(gate_frac)
        history["gate_n"].append(ep["gate_n"])
        history["gated_acc"].append(gated_acc)
        history["all_pseudo_acc"].append(all_pseudo_acc)
        history["gate_top1_share"].append(gate_top1)
        history["gate_class_entropy"].append(gate_ent)
        history["inter_class_cos"].append(inter_cos)
        history["center_norm"].append(float(center.norm()))
        history["val_acc"].append(float(val_acc))
        history["attack_acc"].append(None if attack_acc is None else float(attack_acc))
        history["ge_probe"].append(probe_rank)
        history["epoch_seconds"].append(sec)
        history["shift_aug_effective"].append(aug_max_eff)
        save_json(hist_path, history)
        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                        "epoch": epoch, "history": history}, str(ckpt_path))
        print(json.dumps({"epoch": epoch, "cls": round(history["cls_loss"][-1], 4),
                          "mmd": round(history["mmd_loss"][-1], 6),
                          "proto": round(history["proto_loss"][-1], 5),
                          "beta": round(beta_t, 4),
                          "gate_frac": round(gate_frac, 4),
                          "gated_acc": (None if gated_acc is None else round(gated_acc, 4)),
                          "all_acc": round(all_pseudo_acc, 4),
                          "gate_top1": (None if gate_top1 is None else round(gate_top1, 3)),
                          "cos": round(inter_cos, 4), "aug": aug_max_eff,
                          "val_acc": round(float(val_acc), 4),
                          "ge_probe": probe_rank, "sec": round(sec, 1)}), flush=True)

    probs = predict_probs(model, xa, device=device)
    np.save(str(out_dir / "predictions_attack.npy"), probs)
    final_attack_acc = float((probs.argmax(1) == ya).mean())
    # 终局门控诊断（全 target_adapt，结论用；真实标签只统计）
    model.eval()
    with torch.no_grad():
        n_eval = min(5000, len(xt))
        te = torch.from_numpy(xt[:n_eval]).to(device)
        te1 = shift_augment(te, args.shift_aug_max, "zero")
        te2 = shift_augment(te, args.shift_aug_max, "zero")
        pe1 = F.softmax(model(te1), 1)
        pe2 = F.softmax(model(te2), 1)
        cfe = 0.5 * (pe1.max(1).values + pe2.max(1).values)
        gte = (pe1.argmax(1) == pe2.argmax(1)) & (cfe >= args.tau_gate)
        pa = 0.5 * (pe1 + pe2)
        cp = pa.argmax(1)
        yte = torch.from_numpy(yt[:n_eval]).to(device)
        gd = {"n": n_eval, "gate_frac": float(gte.float().mean()),
              "gated_acc": (float((cp[gte] == yte[gte]).float().mean()) if gte.any() else None),
              "all_pseudo_acc": float((cp == yte).float().mean()),
              "single_view_acc": float((pe1.argmax(1) == yte).float().mean()),
              "agree_rate": float((pe1.argmax(1) == pe2.argmax(1)).float().mean()),
              "mean_conf": float(cfe.mean())}
    save_json(out_dir / "gate_diag_final.json", gd)
    meta.update({
        "epochs_done": history["epochs"][-1],
        "train_seconds": float(sum(history["epoch_seconds"])),
        "sec_per_epoch_mean": float(np.mean(history["epoch_seconds"])),
        "final_val_acc": history["val_acc"][-1],
        "final_attack_acc": final_attack_acc,
        "final_proto_loss": history["proto_loss"][-1],
        "final_gate_frac_mean": float(np.mean(history["gate_frac"])),
        "final_gate_diag": gd,
        "max_memory_allocated_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if device == "cuda" else None,
        "predictions_file": str(out_dir / "predictions_attack.npy"),
        "ckpt_file": str(ckpt_path),
    })
    save_json(out_dir / "run_meta.json", meta)
    print(json.dumps({"done": run, "sec": round(time.time() - t_start, 1),
                      "attack_acc": round(final_attack_acc, 4),
                      "gate": gd}), flush=True)


if __name__ == "__main__":
    main()
