#!/usr/bin/env python3
"""A-E4：XMEGA 真实跨设备实验公共组件。

任务为 9 类 Hamming weight：Y = HW(Sbox[plaintext xor key])，输入 500 点。
GE 评估把 9 类概率映射到 256 个 key 假设：
    score(k) = sum_i log P_model(HW(Sbox[p_i xor k]))
真实 key 的排名即 key rank（0 = 恢复）。
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = ROOT / "outputs/data/xmega_npz"
DEVICES = [f"device0{i}" for i in range(1, 9)]

SBOX = np.array([
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16,
], dtype=np.uint8)
HW = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
LOG9 = math.log(9.0)
MMD_LAYERS = ("conv", "fc1", "fc2")


def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_device(name: str) -> dict:
    z = np.load(DATA_DIR / f"{name}.npz")
    return {k: z[k] for k in z.files}


def load_protocol(target: str):
    """source=device01；target 的 X_train 全部作 target_adapt，X_attack 作 target_attack。"""
    src = load_device("device01")
    tgt = load_device(target)
    xs_raw = src["X_train"][:20000].astype(np.float32)
    xv_raw = src["X_train"][20000:25000].astype(np.float32)
    mean = float(xs_raw.mean())
    std = float(xs_raw.std())
    norm = lambda a: (((a.astype(np.float32) - mean) / std)[:, None, :])
    data = {
        "source_train_x": norm(xs_raw),
        "source_train_y": src["Y_train"][:20000].astype(np.int64),
        "source_val_x": norm(xv_raw),
        "source_val_y": src["Y_train"][20000:25000].astype(np.int64),
        "target_adapt_x": norm(tgt["X_train"]),
        "target_attack_x": norm(tgt["X_attack"]),
        "target_attack_y": tgt["Y_attack"].astype(np.int64),
        "target_attack_plaintext": tgt["plaintexts_attack"].reshape(-1).astype(np.uint8),
        "target_key": int(tgt["key"]),
        "source_key": int(src["key"]),
        "norm_mean": mean,
        "norm_std": std,
        "source_train_raw_mean": float(xs_raw.mean()),
        "source_train_raw_std": float(xs_raw.std()),
        "target_adapt_raw_mean": float(tgt["X_train"].mean()),
        "target_adapt_raw_std": float(tgt["X_train"].std()),
        "target_attack_raw_mean": float(tgt["X_attack"].mean()),
        "target_attack_raw_std": float(tgt["X_attack"].std()),
        "source_train_shape": list(xs_raw.shape),
        "target_adapt_shape": list(tgt["X_train"].shape),
        "target_attack_shape": list(tgt["X_attack"].shape),
    }
    return data


def shift_augment(x, max_shift, mode="edge", frac=1.0, generator=None):
    """与 ASCAD 实验同一随机平移实现；XMEGA 主配方 mode=edge（避免零填充悬崖）。"""
    if max_shift <= 0:
        return x
    b, _, length = x.shape
    shifts = torch.randint(-int(max_shift), int(max_shift) + 1, (b,),
                            device=x.device, generator=generator)
    if frac < 1.0:
        keep = torch.rand(b, device=x.device) < frac
        shifts = torch.where(keep, shifts, torch.zeros_like(shifts))
    idx = torch.arange(length, device=x.device).unsqueeze(0) - shifts.unsqueeze(1)
    if mode == "edge":
        out = x.gather(2, idx.clamp(0, length - 1).unsqueeze(1))
    else:
        valid = ((idx >= 0) & (idx < length)).unsqueeze(1).to(x.dtype)
        out = x.gather(2, idx.clamp(0, length - 1).unsqueeze(1)) * valid
    return out


class XMEGACNN(nn.Module):
    """官方五层 CNN 的 500 点 / 9 类版本；层序与 train_e0_torch.py 完全一致。"""

    def __init__(self, num_classes=9, input_length=500):
        super().__init__()
        blocks = []
        c_in = 1
        for c_out in [64, 128, 256, 512, 512]:
            blocks += [nn.Conv1d(c_in, c_out, 11, padding=5), nn.ReLU(),
                       nn.AvgPool1d(2, 2)]
            c_in = c_out
        self.convs = nn.Sequential(*blocks)
        self.flat_dim = (input_length // 32) * 512
        self.fc1 = nn.Linear(self.flat_dim, 4096)
        self.fc2 = nn.Linear(4096, 4096)
        self.fc3 = nn.Linear(4096, num_classes)
        self.relu = nn.ReLU()
        self.num_classes = num_classes

    def representations(self, x):
        h = self.convs(x).flatten(1)
        h1 = self.relu(self.fc1(h))
        h2 = self.relu(self.fc2(h1))
        return {"conv": h, "fc1": h1, "fc2": h2}

    def logits_from_reps(self, reps):
        return self.fc3(reps["fc2"])

    def features(self, x):
        return self.representations(x)["fc1"]

    def logits_from_features(self, f):
        return self.fc3(self.relu(self.fc2(f)))

    def forward(self, x):
        return self.logits_from_reps(self.representations(x))


class UDANet(nn.Module):
    """DANN / CDAN 包装；域判别器输入与 A-E2 相同。"""

    def __init__(self, method, num_classes=9, input_length=500, proj_dim=1024,
                 map_seed=1234):
        super().__init__()
        self.backbone = XMEGACNN(num_classes=num_classes, input_length=input_length)
        self.method = method
        self.feat_dim = 4096
        self.num_classes = num_classes
        if method == "dann":
            self.discriminator = DomainDiscriminator(self.feat_dim)
            self.cdan_map = None
        elif method == "cdan":
            self.cdan_map = RandomMultilinearMap(self.feat_dim, num_classes, proj_dim,
                                                 map_seed)
            self.discriminator = DomainDiscriminator(proj_dim)
        else:
            raise ValueError(method)
        self.proj_dim = proj_dim

    def features(self, x):
        return self.backbone.features(x)

    def logits_from_features(self, f):
        return self.backbone.logits_from_features(f)

    def forward(self, x):
        f = self.features(x)
        return self.logits_from_features(f), f

    def domain_logits(self, f, logits, lambda_adv):
        if self.method == "dann":
            z = F.normalize(f, dim=1) * math.sqrt(self.feat_dim)
        else:
            g = torch.softmax(logits, dim=1)
            z = self.cdan_map(f, g)
        return self.discriminator(grad_reverse(z, lambda_adv))


class CDPANet(nn.Module):
    def __init__(self, num_classes=9, input_length=500):
        super().__init__()
        self.backbone = XMEGACNN(num_classes=num_classes, input_length=input_length)

    def representations(self, x):
        return self.backbone.representations(x)

    def logits_from_reps(self, reps):
        return self.backbone.logits_from_reps(reps)

    def forward(self, x):
        return self.logits_from_reps(self.representations(x))

    def forward_pair(self, xs, xt, layers=MMD_LAYERS):
        rs = self.representations(xs)
        rt = self.representations(xt)
        terms = {k: mmd_rbf(rs[k], rt[k]) for k in layers}
        return self.logits_from_reps(rs), terms


class DomainDiscriminator(nn.Module):
    def __init__(self, in_dim, hidden=1024, mid=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, mid), nn.ReLU(),
            nn.Linear(mid, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


class RandomMultilinearMap(nn.Module):
    def __init__(self, feat_dim, num_classes, proj_dim, seed):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        rf = torch.randn(feat_dim, proj_dim, generator=g) / math.sqrt(feat_dim)
        rg = torch.randn(num_classes, proj_dim, generator=g)
        self.register_buffer("rf", rf)
        self.register_buffer("rg", rg)
        self.feat_dim = feat_dim
        self.proj_dim = proj_dim
        self.scale = math.sqrt(feat_dim)

    def forward(self, f, g):
        f_unit = F.normalize(f, dim=1)
        u = (f_unit @ self.rf) * self.scale
        v = g @ self.rg
        return u * v


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = float(lam)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def grad_reverse(x, lam):
    return _GradReverse.apply(x, lam)


def _sq_dists(source, target):
    n = source.size(0)
    m = target.size(0)
    total = torch.cat([source, target], dim=0)
    sq = total.pow(2).sum(dim=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (total @ total.t())
    return d2.clamp_min_(0.0), n, m


def mmd_rbf(source, target, kernel_mul=2.0, kernel_num=5):
    d2, n, m = _sq_dists(source, target)
    n_samples = n + m
    denom = max(n_samples * n_samples - n_samples, 1)
    bandwidth = float(d2.detach().sum().item() / denom)
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        bandwidth = 1.0
    bandwidth /= kernel_mul ** (kernel_num // 2)
    kernels = None
    for i in range(kernel_num):
        bw = bandwidth * (kernel_mul ** i)
        k = torch.exp(-d2 / bw)
        kernels = k if kernels is None else kernels + k
    XX = kernels[:n, :n]
    YY = kernels[n:, n:]
    XY = kernels[:n, n:]
    YX = kernels[n:, :n]
    return torch.mean(XX + YY - XY - YX)


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


@torch.no_grad()
def predict_probs(model, x, device="cuda", batch=1000):
    model.eval()
    out = []
    for s in range(0, len(x), batch):
        xb = torch.from_numpy(x[s:s + batch]).to(device)
        logits = model(xb)
        if isinstance(logits, tuple):
            logits = logits[0]
        out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def accuracy(model, x, y, device="cuda", batch=1000):
    model.eval()
    correct = 0
    for s in range(0, len(x), batch):
        xb = torch.from_numpy(x[s:s + batch]).to(device)
        logits = model(xb)
        if isinstance(logits, tuple):
            logits = logits[0]
        correct += int((logits.argmax(1).cpu().numpy() == y[s:s + batch]).sum())
    return correct / max(len(x), 1)


def ge_curve(probs, plaintext, key, step=100, prior=None):
    """返回 [(n_traces, rank)]；rank 为真实 key 在 256 个假设中的平均排名。

    prior 非空时做先验校正：score(k) = sum_t [log p_model(HW(p_t xor k)) -
    log prior(HW(p_t xor k))]，用于剔除 HW 标签先验/常量分类器造成的伪 GE。
    并列名次按平均秩计算（全并列时 rank=127.5，唯一最大时 rank=0）。
    """
    if len(probs) < step:
        return []
    logp = np.log(np.clip(probs.astype(np.float64), 1e-12, 1.0))
    logprior = None
    if prior is not None:
        logprior = np.log(np.clip(np.asarray(prior, dtype=np.float64), 1e-12, 1.0))
    scores = np.zeros(256, dtype=np.float64)
    out = []
    for end in range(step, len(probs) + 1, step):
        sl = slice(end - step, end)
        values = HW[SBOX[np.bitwise_xor(plaintext[sl][None, :].astype(np.uint8),
                                        np.arange(256, dtype=np.uint8)[:, None])]]
        # values: (256, step) -> logp[step, 9] 按位取概率
        gathered = logp[sl][np.arange(step)[None, :], values.astype(np.int64)]
        if logprior is not None:
            gathered = gathered - logprior[values.astype(np.int64)]
        scores += gathered.sum(axis=1)
        s_key = scores[int(key)]
        greater = float(np.sum(scores > s_key))
        equal = float(np.sum(scores == s_key))
        rank = greater + 0.5 * (equal - 1.0)
        out.append((end, rank))
    return out


def stable_ntge(curve):
    """末尾连续零段的起点；若最后一个点非零则 None。"""
    if not curve or curve[-1][1] != 0:
        return None
    start = curve[-1][0]
    for traces, rank in reversed(curve):
        if rank != 0:
            break
        start = traces
    return int(start)


def first_ntge(curve):
    for traces, rank in curve:
        if rank == 0:
            return int(traces)
    return None


def calibration_stats(probs, labels):
    p = probs.astype(np.float64)
    pred = p.argmax(1)
    conf = p.max(1)
    correct = (pred == labels)
    n = len(labels)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 16)
    for i in range(15):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += abs(correct[m].mean() - conf[m].mean()) * m.sum() / n
    ent = float(np.mean(-(p * np.log(np.clip(p, 1e-12, 1.0))).sum(1)))
    return {
        "accuracy": float(correct.mean()),
        "ece_15bin": float(ece),
        "confident_wrong_ge_0.9": float(np.mean((conf >= 0.9) & (~correct))),
        "confident_wrong_ge_0.99": float(np.mean((conf >= 0.99) & (~correct))),
        "frac_conf_ge_0.9": float(np.mean(conf >= 0.9)),
        "mean_entropy_nats": ent,
        "mean_max_softmax": float(conf.mean()),
        "top1_share": float(np.bincount(pred, minlength=9).max() / n),
        "unique_pred_classes": int(len(np.unique(pred))),
    }


def monitor_stats(probs):
    p = np.asarray(probs, dtype=np.float64)
    return {
        "accuracy": None,
        "ece_15bin": None,
        "mean_max_softmax": float(p.max(1).mean()),
        "mean_entropy_nats": float(np.mean(-(p * np.log(np.clip(p, 1e-12, 1.0))).sum(1))),
        "top1_share": float(np.bincount(p.argmax(1), minlength=9).max() / len(p)),
        "unique_pred_classes": int(len(np.unique(p.argmax(1)))),
    }


def collapse_level(top1_share):
    if top1_share > 0.50:
        return "COLLAPSE"
    if top1_share > 0.30:
        return "WARN"
    return "OK"


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_source_ckpt(model, path, device="cpu"):
    sd = torch.load(str(path), map_location=device, weights_only=False)
    model.load_state_dict(sd["model"])
    return sd
