#!/usr/bin/env python3
"""A-E2b：DANN 实现审计的最小对照（A/B/C 三因子 × 3 seeds）。

背景：A-E2 的 DANN 在同协议下明显弱于 CDPA-MMD（d50 NTGE 9167 vs 5700）。
审计发现 3 处与 Ganin 原文的差异，本脚本把它们做成可开关的单因子：
  A: λ 从 0 线性 ramp 到 lambda_adv（原文 λ_p = 2/(1+e^{-10p})-1；此处用前
     ramp_epochs 个 epoch 线性 0→λ 的简化版），默认关；
  B: TTUR：判别器单独用更小的学习率（原文与生成器不同 lr），默认关；
  C: 判别器输入改用 BatchNorm1d(4096) 代替 f_unit*sqrt(d) 的 L2 缩放，
     默认关（默认路径与 A-E2 完全一致，便于对照）。

协议与 A-E2 / B-E3 一致：source_train=fixed[0:45000]，source_val=fixed[45000:50000]，
target_adapt=desync Profiling[0:45000]（无标签），target_attack=desync Attack[0:10000]。
RMSprop lr=1e-5，batch 200，75 epoch，原始 int8 输入，B-E1 同 seed 权重初始化。

逐 epoch 记录：cls/dom loss、d_acc_src/d_acc_tgt、target top-1 占比、预测熵、
源/目标特征 L2 范数、val_acc、GE probe（每 probe_every 个 epoch，probe_traces 条）。
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from uda_common import (B_E1_MODELS, ROOT, UDANet, accuracy, count_params,
                        domain_accuracy, load_domain_data, predict_probs,
                        save_json, seed_everything)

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


class ABUDANet(UDANet):
    """UDANet + 可选 BatchNorm 判别器输入（因子 C）。"""

    def __init__(self, method, num_classes=256, proj_dim=1024, map_seed=1234,
                 disc_bn=False):
        super().__init__(method, num_classes=num_classes, proj_dim=proj_dim,
                         map_seed=map_seed)
        self.disc_bn = nn.BatchNorm1d(self.feat_dim) if disc_bn else None

    def domain_logits(self, f, logits, lambda_adv):
        from uda_common import grad_reverse
        if self.disc_bn is not None:
            z = self.disc_bn(f)
        elif self.method == "dann":
            z = F.normalize(f, dim=1) * math.sqrt(self.feat_dim)
        else:
            g = torch.softmax(logits, dim=1)
            z = self.cdan_map(f, g)
        return self.discriminator(grad_reverse(z, lambda_adv))


def load_init(model, ckpt_path):
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    mapped = {}
    for k, v in sd.items():
        if k.startswith(("convs.", "fc1.", "fc2.")):
            mapped["feature_extractor." + k] = v
        elif k.startswith("fc3."):
            mapped["classifier." + k] = v
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    bad = [n for n in missing if not n.startswith(("discriminator.", "cdan_map.",
                                                   "disc_bn."))]
    if bad or unexpected:
        raise RuntimeError(f"init mapping failed: missing={bad} unexpected={sorted(unexpected)}")
    return len(mapped)


def monitor(model, x, device, n=2000):
    """目标/源特征诊断：top-1 类占比、预测熵、最大概率、特征 L2 范数。"""
    with torch.no_grad():
        xb = torch.from_numpy(x[:n]).to(device)
        f = model.features(xb)
        logits = model.logits_from_features(f)
        p = torch.softmax(logits, 1)
        ent = -(p * torch.log(p.clamp_min(1e-12))).sum(1)
        top1 = torch.bincount(p.argmax(1), minlength=256).float()
        stats = {
            "top1_share": float(top1.max() / p.shape[0]),
            "entropy": float(ent.mean()),
            "max_prob": float(p.max(1).values.mean()),
            "feat_norm": float(f.norm(dim=1).mean()),
        }
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="", help="逗号分隔的 A,B,C；空=与 A-E2 相同的基线")
    ap.add_argument("--shift", required=True, choices=sorted(SHIFT_FILES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=75)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--disc-lr", type=float, default=1e-4)
    ap.add_argument("--lambda-adv", type=float, default=0.1)
    ap.add_argument("--ramp-epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=200)
    ap.add_argument("--n-adapt", type=int, default=45000)
    ap.add_argument("--n-source-train", type=int, default=45000)
    ap.add_argument("--limit-source", type=int, default=0)
    ap.add_argument("--limit-target", type=int, default=0)
    ap.add_argument("--probe-traces", type=int, default=500)
    ap.add_argument("--probe-every", type=int, default=2)
    ap.add_argument("--attack-acc-every", type=int, default=5)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--out-root", default=str(HERE / "results_ab"))
    ap.add_argument("--models-root", default=str(ROOT / "outputs/models/a_e2b"))
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    variants = set(v.strip().upper() for v in args.variant.split(",") if v.strip())
    use_ramp = "A" in variants
    use_ttur = "B" in variants
    use_bn = "C" in variants
    vname = "".join(sorted(variants)) or "base"
    run = f"dann_ab{vname.lower()}_{args.shift}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    out_dir = Path(args.out_root) / run
    model_dir = Path(args.models_root) / run
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    init_ckpt = Path(args.init_ckpt) if args.init_ckpt else B_E1_MODELS / f"cnn_s{args.seed}" / "ckpt.pt"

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
    xdv = data["target_domain_val_x"]
    xa, ya = data["attack_x"], data["attack_true_label"]
    if args.limit_source:
        xs, ys = xs[:args.limit_source], ys[:args.limit_source]
        xv, yv = xv[:args.limit_source], yv[:args.limit_source]
    if args.limit_target:
        xt = xt[:args.limit_target]
        xdv = xdv[:args.limit_target]

    model = ABUDANet("dann", disc_bn=use_bn, map_seed=args.seed + 1000).to(device)
    load_init(model, init_ckpt)
    if use_ttur:
        # 因子 B：生成器/判别器分开，判别器更高学习率（原论文 TTUR）
        gen_params = [p for n, p in model.named_parameters()
                      if not n.startswith("discriminator.")]
        disc_params = [p for p in model.discriminator.parameters()]
        opt = torch.optim.RMSprop(gen_params, lr=args.lr)
        opt_d = torch.optim.RMSprop(disc_params, lr=args.disc_lr)
    else:
        # 基线/A/C：与 A-E2 train_uda.py 完全一致——单个优化器覆盖全部参数
        opt = torch.optim.RMSprop(model.parameters(), lr=args.lr)
        opt_d = None
    ce = nn.CrossEntropyLoss()
    bce = nn.BCEWithLogitsLoss()

    history = {k: [] for k in ("epochs", "cls_loss", "dom_loss", "d_acc_src", "d_acc_tgt",
                               "val_acc", "attack_acc", "ge_probe", "epoch_seconds",
                               "lam", "tgt_top1_share", "tgt_entropy", "tgt_max_prob",
                               "tgt_feat_norm", "src_feat_norm")}
    start_epoch = 0
    ckpt_path = model_dir / "ckpt.pt"
    hist_path = out_dir / "history.json"
    if ckpt_path.exists() and hist_path.exists():
        state = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if opt_d is not None and "optimizer_d" in state:
            opt_d.load_state_dict(state["optimizer_d"])
        history = state["history"]
        start_epoch = state["epoch"]
        print(f"[resume] {run} from epoch {start_epoch}", flush=True)

    diag_before = domain_accuracy(model, xv, xdv, args.lambda_adv, device=device)
    meta = {
        "run": run, "family": "a_e2b_dann_audit", "variants": sorted(variants),
        "factor_A_lambda_ramp": use_ramp, "factor_B_ttur": use_ttur,
        "factor_C_disc_bn": use_bn,
        "shift": args.shift, "seed": args.seed, "epochs_planned": args.epochs,
        "optimizer": "RMSprop", "lr": args.lr,
        "disc_lr": args.disc_lr if use_ttur else args.lr,
        "lambda_adv": args.lambda_adv, "ramp_epochs": args.ramp_epochs if use_ramp else None,
        "disc_input": "BatchNorm1d(4096)" if use_bn else "L2-unit * sqrt(4096)",
        "batch_size": args.batch_size, "n_params_total": count_params(model),
        "n_params_discriminator": count_params(model.discriminator),
        "source_train": int(len(xs)), "source_val": int(len(xv)),
        "target_adapt": int(len(xt)), "target_attack": int(len(xa)),
        "real_key_byte": int(data["real_key_byte"]),
        "dataset_keys_equal": bool(data["keys_equal"]),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch": torch.__version__,
        "protocol_note": "与 A-E2/B-E3 相同：target_adapt 无标签，target_attack 只做评估",
    }
    save_json(out_dir / "run_meta.json", meta)
    print(json.dumps({"start": {"run": run, "variants": sorted(variants)}}), flush=True)

    n, bs, nt = len(xs), args.batch_size, len(xt)
    t_start = time.time()
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        t0 = time.time()
        lam = args.lambda_adv * min(1.0, epoch / max(1, args.ramp_epochs)) if use_ramp else args.lambda_adv
        perm = np.random.permutation(n)
        tgt_perm = np.random.permutation(nt)
        tgt_ptr = 0
        ep = {"cls": 0.0, "dom": 0.0, "dsrc": 0, "dtgt": 0, "cnt": 0}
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
            fs = model.features(xb)
            ft = model.features(tb)
            logits_s = model.logits_from_features(fs)
            logits_t = model.logits_from_features(ft)
            cls_loss = ce(logits_s, yb)
            d_s = model.domain_logits(fs, logits_s, lam)
            d_t = model.domain_logits(ft, logits_t, lam)
            d_logits = torch.cat([d_s, d_t])
            d_labels = torch.cat([torch.zeros(k, device=device), torch.ones(k, device=device)])
            dom_loss = bce(d_logits, d_labels)
            loss = cls_loss + dom_loss
            opt.zero_grad()
            if opt_d is not None:
                opt_d.zero_grad()
            loss.backward()
            opt.step()
            if opt_d is not None:
                opt_d.step()
            ep["cls"] += float(cls_loss.item()) * k
            ep["dom"] += float(dom_loss.item()) * k
            ep["dsrc"] += int(((d_s > 0).logical_not()).sum().item())
            ep["dtgt"] += int((d_t > 0).sum().item())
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
        mt = monitor(model, xt, device)
        ms = monitor(model, xv, device, n=1000)
        sec = time.time() - t0
        history["epochs"].append(epoch)
        history["cls_loss"].append(ep["cls"] / ep["cnt"])
        history["dom_loss"].append(ep["dom"] / ep["cnt"])
        history["d_acc_src"].append(ep["dsrc"] / ep["cnt"])
        history["d_acc_tgt"].append(ep["dtgt"] / ep["cnt"])
        history["val_acc"].append(float(val_acc))
        history["attack_acc"].append(None if attack_acc is None else float(attack_acc))
        history["ge_probe"].append(probe_rank)
        history["epoch_seconds"].append(sec)
        history["lam"].append(lam)
        history["tgt_top1_share"].append(mt["top1_share"])
        history["tgt_entropy"].append(mt["entropy"])
        history["tgt_max_prob"].append(mt["max_prob"])
        history["tgt_feat_norm"].append(mt["feat_norm"])
        history["src_feat_norm"].append(ms["feat_norm"])
        save_json(hist_path, history)
        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                        **({"optimizer_d": opt_d.state_dict()} if opt_d is not None else {}),
                        "epoch": epoch,
                        "history": history}, str(ckpt_path))
        print(json.dumps({"epoch": epoch, "lam": round(lam, 4),
                          "cls": round(history["cls_loss"][-1], 4),
                          "dom": round(history["dom_loss"][-1], 4),
                          "d_src": round(history["d_acc_src"][-1], 3),
                          "d_tgt": round(history["d_acc_tgt"][-1], 3),
                          "top1": round(mt["top1_share"], 3),
                          "H": round(mt["entropy"], 3),
                          "val_acc": round(float(val_acc), 4),
                          "ge_probe": probe_rank, "sec": round(sec, 1)}), flush=True)

    probs = predict_probs(model, xa, device=device)
    np.save(str(out_dir / "predictions_attack.npy"), probs)
    final_attack_acc = float((probs.argmax(1) == ya).mean())
    diag_after = domain_accuracy(model, xv, xdv, args.lambda_adv, device=device)
    save_json(out_dir / "domain_diag.json", {"before": diag_before, "after": diag_after})
    meta.update({
        "epochs_done": history["epochs"][-1],
        "train_seconds": float(sum(history["epoch_seconds"])),
        "sec_per_epoch_mean": float(np.mean(history["epoch_seconds"])),
        "final_val_acc": history["val_acc"][-1],
        "final_attack_acc": final_attack_acc,
        "final_tgt_top1_share": history["tgt_top1_share"][-1],
        "final_tgt_entropy": history["tgt_entropy"][-1],
        "max_memory_allocated_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if device == "cuda" else None,
        "predictions_file": str(out_dir / "predictions_attack.npy"),
        "ckpt_file": str(ckpt_path),
    })
    save_json(out_dir / "run_meta.json", meta)
    print(json.dumps({"done": run, "sec": round(time.time() - t_start, 1),
                      "attack_acc": round(final_attack_acc, 4)}), flush=True)


if __name__ == "__main__":
    main()
