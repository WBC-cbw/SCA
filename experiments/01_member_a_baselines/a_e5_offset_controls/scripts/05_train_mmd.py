#!/usr/bin/env python3
"""A-E4：XMEGA 真实跨设备适应训练（CDPA-MMD / 增广 / 增广+MMD / DANN / CDAN-SCA）。

所有方法从同一 seed 的 device01 源模型初始化；target_adapt 只用 X，不用 Y。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "a_e4_real_device" / "scripts"))
from xmega_common import (CDPANet, HERE, LOG9, MMD_LAYERS, ROOT, UDANet, accuracy,
                          calibration_stats, collapse_level, count_params,
                          first_ntge, ge_curve, load_protocol, monitor_stats,
                          predict_probs, save_json, seed_everything, shift_augment,
                          stable_ntge)

HERE = Path(__file__).resolve().parents[1]

METHODS = {
    "cdpa_mmd": dict(net="cdpa", lam_mmd=0.1, aug=False),
    "aug_only": dict(net="cdpa", lam_mmd=0.0, aug=True),
    "aug_mmd": dict(net="cdpa", lam_mmd=0.1, aug=True),
    "dann": dict(net="dann", lam_mmd=0.0, aug=False),
    "cdan_sca": dict(net="cdan", lam_mmd=0.0, aug=False),
}


def domain_accuracy(model, xs, xt, lam, batch=1000):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for s in range(0, len(xs), batch):
            xb = torch.from_numpy(xs[s:s+batch]).to(next(model.parameters()).device)
            f = model.features(xb)
            d = model.domain_logits(f, model.logits_from_features(f), lam)
            correct += int((d < 0).sum().item()); total += len(xb)
        for s in range(0, len(xt), batch):
            xb = torch.from_numpy(xt[s:s+batch]).to(next(model.parameters()).device)
            f = model.features(xb)
            d = model.domain_logits(f, model.logits_from_features(f), lam)
            correct += int((d > 0).sum().item()); total += len(xb)
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=sorted(METHODS))
    ap.add_argument("--target", required=True, choices=["device02", "device04", "device05", "device06", "device07", "device08"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=75)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=200)
    ap.add_argument("--lambda-adv", type=float, default=0.1)
    ap.add_argument("--lambda-mmd", type=float, default=None)
    ap.add_argument("--proj-dim", type=int, default=1024)
    ap.add_argument("--shift-aug-max", type=int, default=100)
    ap.add_argument("--shift-aug-warmup", type=int, default=15)
    ap.add_argument("--shift-aug-mode", default="edge", choices=("zero", "edge"))
    ap.add_argument("--probe-every", type=int, default=2)
    ap.add_argument("--probe-traces", type=int, default=500)
    ap.add_argument("--monitor-n", type=int, default=2000)
    ap.add_argument("--diag-n", type=int, default=5000)
    ap.add_argument("--limit-source", type=int, default=0)
    ap.add_argument("--limit-target", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cfg = METHODS[args.method]
    lam_mmd = cfg["lam_mmd"] if args.lambda_mmd is None else args.lambda_mmd
    run = f"{args.method}_{args.target}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    out = HERE / "results/runs" / run
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data = load_protocol(args.target)
    xs, ys = data["source_train_x"], data["source_train_y"]
    xv, yv = data["source_val_x"], data["source_val_y"]
    xt = data["target_adapt_x"]
    xa, ya = data["target_attack_x"], data["target_attack_y"]
    pa, key = data["target_attack_plaintext"], data["target_key"]
    if args.limit_source:
        xs, ys = xs[:args.limit_source], ys[:args.limit_source]
    if args.limit_target:
        xt = xt[:args.limit_target]

    if cfg["net"] == "cdpa":
        model = CDPANet(num_classes=9).to(device)
    else:
        model = UDANet(cfg["net"], num_classes=9, proj_dim=args.proj_dim,
                       map_seed=args.seed + 1000).to(device)
    src_ckpt = ROOT / "outputs/models/a_e4" / f"source_s{args.seed}" / "ckpt.pt"
    sd = torch.load(str(src_ckpt), map_location=device, weights_only=False)["model"]
    mapped = {f"backbone.{k}": v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    expected = {n for n in missing if not n.startswith("discriminator.")
                and not n.startswith("cdan_map.")}
    if expected or unexpected:
        raise RuntimeError(f"source load mismatch: missing={sorted(expected)} unexpected={unexpected}")
    print("loaded source", src_ckpt, "missing(non-disc)", sorted(expected)[:5], flush=True)

    opt = torch.optim.RMSprop(model.parameters(), lr=args.lr)
    ce = nn.CrossEntropyLoss()
    bce = nn.BCEWithLogitsLoss()
    n_params = count_params(model)
    n_disc = count_params(model.discriminator) if hasattr(model, "discriminator") else 0
    monitor_x = xt[:min(args.monitor_n, len(xt))]
    diag_x = xt[:min(args.diag_n, len(xt))]
    probe_x = xa[:args.probe_traces]
    probe_p = pa[:args.probe_traces]

    history = {"epochs": [], "cls_loss": [], "adapt_loss": [], "val_acc": [], "attack_acc": [],
               "d_acc_src": [], "d_acc_tgt": [], "mmd": [], "w_mean": [], "monitor": [],
               "ge_probe": [], "epoch_seconds": [], "collapse_flags": [], "aug_shift": [],
               "grad_mmd_ratio": []}
    bs = args.batch_size
    n, nt = len(xs), len(xt)
    t_all = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(n)
        tperm = np.random.permutation(nt); tptr = 0
        ep = {"cls": 0.0, "adapt": 0.0, "mmd": 0.0, "w": 0.0, "dsrc": 0, "dtgt": 0, "cnt": 0}
        cur_shift = 0
        if cfg["aug"] and args.shift_aug_max > 0:
            ramp = 1.0 if args.shift_aug_warmup <= 0 else min(1.0, epoch / float(args.shift_aug_warmup))
            cur_shift = int(round(args.shift_aug_max * ramp))
        for s in range(0, n, bs):
            idx = perm[s:s+bs]; k = len(idx)
            if tptr + k > nt:
                tperm = np.random.permutation(nt); tptr = 0
            tix = tperm[tptr:tptr+k]; tptr += k
            xb = torch.from_numpy(xs[idx]).to(device)
            yb = torch.from_numpy(ys[idx]).to(device)
            tb = torch.from_numpy(xt[tix]).to(device)
            if cur_shift > 0:
                xb = shift_augment(xb, cur_shift, mode=args.shift_aug_mode)
            if cfg["net"] == "cdpa":
                logits_s, terms = model.forward_pair(xb, tb, layers=MMD_LAYERS if lam_mmd > 0 else ())
                cls_loss = ce(logits_s, yb)
                mmd = sum(terms.values()) if terms else torch.zeros((), device=device)
                loss = cls_loss + lam_mmd * mmd
                d_src = d_tgt = None; wmean = 0.0
            else:
                fs = model.features(xb); logits_s = model.logits_from_features(fs)
                ft = model.features(tb); logits_t = model.logits_from_features(ft)
                cls_loss = ce(logits_s, yb)
                d_s = model.domain_logits(fs, logits_s, args.lambda_adv)
                d_t = model.domain_logits(ft, logits_t, args.lambda_adv)
                bce_s = bce(d_s, torch.zeros(k, device=device))
                bce_t = bce(d_t, torch.ones(k, device=device))
                if args.method == "cdan_sca":
                    with torch.no_grad():
                        pt = torch.softmax(logits_t.detach(), 1)
                        w = 1.0 - (-(pt * torch.log(pt.clamp_min(1e-12))).sum(1)) / LOG9
                    adapt = bce_s + (w * bce_t).mean()
                    wmean = float(w.mean().item())
                else:
                    adapt = bce_s + bce_t
                    wmean = 0.0
                loss = cls_loss + adapt
                mmd = torch.zeros((), device=device); d_src, d_tgt = d_s, d_t
            opt.zero_grad(); loss.backward(); opt.step()
            ep["cls"] += float(cls_loss.item()) * k
            ep["adapt"] += float(loss.item() - cls_loss.item()) * k
            ep["mmd"] += float(mmd.item()) * k
            ep["w"] += wmean * k
            if d_src is not None:
                ep["dsrc"] += int((d_src < 0).sum().item()); ep["dtgt"] += int((d_tgt > 0).sum().item())
            ep["cnt"] += k

        model.eval()
        val_acc = accuracy(model, xv, yv, device=device)
        attack_acc = accuracy(model, xa, ya, device=device) if (epoch % 5 == 0 or epoch == args.epochs) else None
        mon = monitor_stats(predict_probs(model, monitor_x, device=device))
        flag = collapse_level(mon["top1_share"])
        probe_rank = None
        if epoch % args.probe_every == 0 or epoch == args.epochs:
            pp = predict_probs(model, probe_x, device=device)
            curve = ge_curve(pp, probe_p, key, step=100)
            probe_rank = curve[-1][1] if curve else None
        sec = time.time() - t0
        dsrc_acc = ep["dsrc"] / ep["cnt"] if d_src is not None else None
        dtgt_acc = ep["dtgt"] / ep["cnt"] if d_src is not None else None
        history["epochs"].append(epoch)
        history["cls_loss"].append(ep["cls"] / ep["cnt"])
        history["adapt_loss"].append(ep["adapt"] / ep["cnt"])
        history["val_acc"].append(val_acc)
        history["attack_acc"].append(attack_acc)
        history["d_acc_src"].append(dsrc_acc)
        history["d_acc_tgt"].append(dtgt_acc)
        history["mmd"].append(ep["mmd"] / ep["cnt"] if lam_mmd > 0 else None)
        history["w_mean"].append(ep["w"] / ep["cnt"] if args.method == "cdan_sca" else None)
        history["monitor"].append(mon)
        history["ge_probe"].append(probe_rank)
        history["epoch_seconds"].append(sec)
        history["collapse_flags"].append(flag)
        history["aug_shift"].append(cur_shift)
        print(json.dumps({"epoch": epoch, "cls": round(ep["cls"]/ep["cnt"], 4),
                          "adapt": round(ep["adapt"]/ep["cnt"], 4),
                          "mmd": round(ep["mmd"]/ep["cnt"], 4) if lam_mmd > 0 else None,
                          "w": round(ep["w"]/ep["cnt"], 3) if args.method == "cdan_sca" else None,
                          "d_src": round(dsrc_acc, 3) if dsrc_acc is not None else None,
                          "d_tgt": round(dtgt_acc, 3) if dtgt_acc is not None else None,
                          "val_acc": round(val_acc, 4), "ge_probe": probe_rank,
                          "top1": round(mon["top1_share"], 3), "aug": cur_shift,
                          "sec": round(sec, 1)}), flush=True)

    probs = predict_probs(model, xa, device=device)
    curve = ge_curve(probs, pa, key)
    cal = calibration_stats(probs, ya)
    diag_probs = predict_probs(model, diag_x, device=device)
    np.save(out / "predictions_attack.npy", probs.astype(np.float32))
    np.savez_compressed(out / "diag_target_adapt.npz", probs=diag_probs.astype(np.float32),
                        entropy=(-(diag_probs*np.log(np.clip(diag_probs, 1e-12, 1))).sum(1)).astype(np.float32),
                        top1=diag_probs.argmax(1).astype(np.uint8))
    result = {
        "run": run, "method": args.method, "target_device": args.target, "seed": args.seed,
        "key": key, "accuracy": cal["accuracy"], "calibration": cal,
        "ge_curve": [{"traces": t, "ge": g} for t, g in curve],
        "ntge_first": first_ntge(curve), "ntge_stable": stable_ntge(curve),
        "ge_at_5000": curve[-1][1] if curve else None,
        "sr_at_5000": int(bool(curve and curve[-1][1] == 0)),
        "N_attack": 5000, "N_total": 5000 + 25000,
        "ntge_first_total": (first_ntge(curve) or 10000) + 25000,
        "ntge_stable_total": (stable_ntge(curve) or 10000) + 25000,
        "params": n_params, "disc_params": n_disc,
        "train_seconds": round(time.time() - t_all, 1),
        "source_ckpt": str(src_ckpt),
        "data": {k: data[k] for k in ("norm_mean", "norm_std", "target_adapt_raw_mean",
                                      "target_adapt_raw_std", "target_attack_raw_mean")},
    }
    meta = dict(result)
    meta.update({"epochs": args.epochs, "lr": args.lr, "batch_size": bs,
                 "optimizer": "RMSprop", "lambda_adv": args.lambda_adv,
                 "lambda_mmd": lam_mmd, "proj_dim": args.proj_dim,
                 "shift_aug_max": args.shift_aug_max,
                 "shift_aug_warmup": args.shift_aug_warmup,
                 "shift_aug_mode": args.shift_aug_mode,
                 "augmentation_active": bool(cfg["aug"]),
                 "target_adapt_used": len(xt), "target_adapt_labels_used": False,
                 "source_train": list(xs.shape), "source_val": list(xv.shape)})
    save_json(out / "eval.json", result)
    save_json(out / "meta.json", meta)
    save_json(out / "history.json", history)
    print("RESULT", json.dumps({k: result[k] for k in (
        "run", "accuracy", "ntge_first", "ntge_stable", "ge_at_5000", "sr_at_5000",
        "train_seconds")}), flush=True)


if __name__ == "__main__":
    main()
