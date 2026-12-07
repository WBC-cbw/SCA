# -*- coding: utf-8 -*-
"""Work item 2A: is position locking specific to the official CNN?

For each B-E1 backbone (MLP / official CNN / ResNet1D) x seed (42/43/44),
apply deterministic left/right shifts s in {0,5,10,25,50,75,100,150,200,250}
to the source validation traces (Profiling[45000:50000]) and measure
accuracy, cross-entropy, mean per-trace key rank, and cumulative GE@5000.
No retraining; checkpoints are the final epoch of B-E1.
"""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path
import h5py, numpy as np, torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
ASCAD = Path("D:/sca_project/ASCAD_data/ASCAD.h5")
B1 = ROOT / "experiments/02_member_b_method/b_e1_architecture_same_domain/scripts/train_b_e1.py"
CKPT = ROOT / "outputs/models/b_e1"
OUT = HERE / "results"

def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

b1 = load_mod(B1, "b1_train")
ev = load_mod(ROOT / "experiments/cdan-sca-diagnosis/scripts/evaluate_ascad.py", "eval_ascad")

def shift_fixed(x, s, direction):
    if s == 0: return x
    out = torch.zeros_like(x); L = x.shape[-1]; sh = direction * s
    if sh > 0: out[..., sh:] = x[..., :L - sh]
    else: out[..., :L + sh] = x[..., -sh:]
    return out

@torch.no_grad()
def infer_probs(model, x, device, batch=1000):
    ps = []
    for i in range(0, len(x), batch):
        ps.append(F.softmax(model(x[i:i+batch].to(device)).float(), dim=1).cpu())
    return torch.cat(ps).numpy()

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, torch.cuda.get_device_name(0) if device == "cuda" else "", flush=True)
    with h5py.File(ASCAD, "r") as f:
        x_np = f["Profiling_traces/traces"][45000:50000]
        y_np = f["Profiling_traces/labels"][45000:50000]
        meta = np.array(f["Profiling_traces/metadata"])
        pt, key = np.asarray(meta["plaintext"]), np.asarray(meta["key"])
    x = torch.from_numpy(np.asarray(x_np, dtype=np.float32)).unsqueeze(1)
    y = torch.from_numpy(np.asarray(y_np, dtype=np.int64))
    print("val", tuple(x.shape), flush=True)
    S = [0, 5, 10, 25, 50, 75, 100, 150, 200, 250]
    res = {"meta": {"n_val": int(len(x)), "s_values": S, "dirs": [1, -1],
                    "shift": "zero-fill, +1 = shift right (later samples)",
                    "metrics": "acc / CE / mean per-trace rank / cumulative GE@5000",
                    "checkpoints": "B-E1 final epoch", "device": device}, "results": {}}
    for arch in ("mlp", "cnn", "resnet1d"):
        res["results"][arch] = {}
        for seed in (42, 43, 44):
            ck = CKPT / f"{arch}_s{seed}" / "ckpt.pt"
            model = b1.ARCHS[arch]().to(device)
            model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False))
            model.eval()
            per = {}
            for d in (1, -1):
                for s in S:
                    xs = shift_fixed(x, s, d)
                    probs = infer_probs(model, xs, device)
                    pr = torch.from_numpy(probs)
                    yt = F.one_hot(y, 256).float()
                    ce = float(-(yt * torch.log(pr.clamp_min(1e-36))).sum(1).mean())
                    acc = float((pr.argmax(1) == y).float().mean())
                    p_true = pr.gather(1, y[:, None]).squeeze(1)
                    mrank = float((pr > p_true[:, None]).sum(1).float().mean() + 1.0)
                    curve = ev.ranks(probs, pt, key, 2, 100)
                    ge = curve[-1][1]
                    per[f"{d:+d}_{s}"] = dict(acc=acc, ce=ce, mean_rank=mrank, ge5000=ge)
                    print(f"{arch} s{seed} dir{d:+d} s={s:3d} acc={acc:.5f} ce={ce:.3f} mrank={mrank:6.2f} ge={ge}", flush=True)
            res["results"][arch][str(seed)] = per
    (OUT / "position_sensitivity.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("saved", OUT / "position_sensitivity.json")

if __name__ == "__main__":
    main()
