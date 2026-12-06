# -*- coding: utf-8 -*-
"""Shift-sensitivity curve of the source model on ASCAD source_val.

For each B-E1 checkpoint (cnn_s42/43/44) and each deterministic shift s and
direction (+1 = shift right, -1 = shift left), measure accuracy / CE / mean
key rank on source_val (fixed-key Profiling[45000:50000]). A random-shift
column (matching the training operator) is included as reference.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import h5py

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "experiments/00_common_e0/scripts"))
from train_e0_torch import OfficialCNN  # noqa: E402

ASCAD = Path("D:/sca_project/ASCAD_data/ASCAD.h5")
CKPT = REPO / "outputs/models/b_e1"
OUT = Path(__file__).resolve().parents[1] / "results"

def shift_fixed(x, s, direction):
    if s == 0:
        return x
    out = torch.zeros_like(x)
    L = x.shape[-1]
    sh = direction * s
    if sh > 0:
        out[..., sh:] = x[..., :L - sh]
    else:
        out[..., :L + sh] = x[..., -sh:]
    return out

def shift_random(x, s, gen):
    if s == 0:
        return x
    B, _, L = x.shape
    shifts = torch.randint(-s, s + 1, (B,), generator=gen).tolist()
    out = torch.zeros_like(x)
    for i in range(B):
        sh = int(shifts[i])
        if sh > 0:
            out[i, :, sh:] = x[i, :, :L - sh]
        elif sh < 0:
            out[i, :, :L + sh] = x[i, :, -sh:]
        else:
            out[i] = x[i]
    return out

@torch.no_grad()
def evaluate(model, x, y, device, batch=512):
    n = x.shape[0]
    correct = 0
    ce_sum = 0.0
    rank_sum = 0.0
    for i in range(0, n, batch):
        xb = x[i:i + batch].to(device)
        yb = y[i:i + batch].to(device)
        logits = model(xb)
        p = F.softmax(logits.float(), dim=1)
        correct += (logits.argmax(1) == yb).sum().item()
        ce_sum += F.cross_entropy(logits.float(), yb, reduction="sum").item()
        p_true = p.gather(1, yb[:, None]).squeeze(1)
        rank = (p > p_true[:, None]).sum(1).float() + 1.0
        rank_sum += rank.sum().item()
    return dict(acc=correct / n, ce=ce_sum / n, rank=rank_sum / n)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--s", type=int, nargs="+", default=[0, 5, 10, 25, 50, 75, 100, 150, 200, 250])
    ap.add_argument("--dirs", type=int, nargs="+", default=[1, -1])
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    with h5py.File(ASCAD, "r") as f:
        x_np = f["Profiling_traces/traces"][45000:50000]
        y_np = f["Profiling_traces/labels"][45000:50000]
    x = torch.from_numpy(np.asarray(x_np, dtype=np.float32)).unsqueeze(1)
    y = torch.from_numpy(np.asarray(y_np, dtype=np.int64))
    print("source_val:", tuple(x.shape), "class hist min/max:", np.bincount(y_np).min(), np.bincount(y_np).max(), flush=True)

    res = {"meta": {"n_val": int(x.shape[0]), "s_values": args.s, "dirs": args.dirs,
                    "random": bool(args.random), "device": device,
                    "checkpoints": [str(CKPT / ("cnn_s%d" % s) / "ckpt.pt") for s in args.seeds]},
           "results": {}}
    for seed in args.seeds:
        ck = CKPT / ("cnn_s%d" % seed) / "ckpt.pt"
        model = OfficialCNN().to(device)
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(sd)
        model.eval()
        per = {"ckpt": str(ck), "dirs": {}}
        for d in args.dirs:
            rows = {}
            for s in args.s:
                t0 = time.time()
                xs = shift_fixed(x, s, d)
                m = evaluate(model, xs, y, device)
                m["sec"] = round(time.time() - t0, 2)
                rows[str(s)] = m
                print("seed %d dir %+d s=%3d acc=%.5f ce=%.4f rank=%7.2f (%.1fs)" % (
                    seed, d, s, m["acc"], m["ce"], m["rank"], m["sec"]), flush=True)
            per["dirs"][str(d)] = rows
        if args.random:
            rows = {}
            try:
                for s in args.s:
                    gen = torch.Generator().manual_seed(seed * 1000 + s)
                    xs = shift_random(x, s, gen)
                    m = evaluate(model, xs, y, device)
                    rows[str(s)] = m
                    print("seed %d dir rand s=%3d acc=%.5f ce=%.4f rank=%7.2f" % (
                        seed, s, m["acc"], m["ce"], m["rank"]), flush=True)
            except Exception as e:
                print("rand failed:", repr(e), flush=True)
            per["dirs"]["rand"] = rows
        res["results"][str(seed)] = per

    OUT.mkdir(parents=True, exist_ok=True)
    suffix = ("_" + args.tag) if args.tag else ""
    p = OUT / ("sensitivity_curve" + suffix + ".json")
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("WROTE", p, flush=True)

if __name__ == "__main__":
    main()
