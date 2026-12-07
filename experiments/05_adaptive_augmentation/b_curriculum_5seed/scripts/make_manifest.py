#!/usr/bin/env python3
"""Manifest: local experiment files + reused controls + remote curriculum checkpoints.

The 10 curriculum checkpoints live on the GPU server (they are ~285 MB each and are
not copied into the repo). Their paths and sizes are recorded here; the hashes are
computed on the server and written by `scripts/remote_model_manifest.sh`.
"""
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
LOCAL_MODELS = REPO / "outputs/models"          # nothing for this experiment locally
B1_MODELS = REPO / "outputs/models/b_e1"
DATASETS = {
    "fixed": Path("D:/sca_project/ASCAD_data/ASCAD.h5"),
    "desync50": Path("D:/sca_project/ASCAD_data/ASCAD_desync50.h5"),
    "desync100": Path("D:/sca_project/ASCAD_data/ASCAD_desync100.h5"),
}
SKIP_DIRS = {".mplconfig", "__pycache__"}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=str(REPO), text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def iter_files(root):
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        parts = p.relative_to(root).parts
        if rel.startswith("manifests/") or any(
                part in SKIP_DIRS or part.startswith("matplotlib-") for part in parts):
            continue
        yield rel, p


def main():
    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    files = [{"path": rel, "bytes": p.stat().st_size, "sha256": sha256(p)}
             for rel, p in iter_files(HERE)]
    remote = json.loads((HERE / "manifests/remote_models.json").read_text(encoding="utf-8")) \
        if (HERE / "manifests/remote_models.json").exists() else {"runs": []}
    init = []
    for seed in (45, 46):
        p = B1_MODELS / f"cnn_s{seed}" / "ckpt.pt"
        if p.exists():
            init.append({"role": f"init_source_only_s{seed}", "path": str(p),
                         "bytes": p.stat().st_size, "sha256": sha256(p)})
    datasets = [{"name": k, "path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
                for k, p in DATASETS.items() if p.exists()]
    out = {
        "experiment": "05_adaptive_augmentation / b_curriculum_5seed",
        "generated_at": now,
        "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "host": platform.node(),
        "files": files,
        "files_total": len(files),
        "files_bytes": sum(f["bytes"] for f in files),
        "archived_models": {
            "location": "GPU server (not in git, ~285 MB each)",
            "root": "/data/ai4sci4/uda_sca_2026/models/a9_curriculum",
            "runs": remote.get("runs", []),
            "total_bytes": sum(m["bytes"] for m in remote.get("runs", [])),
        },
        "reused_init": init,
        "datasets": datasets,
        "notes": [
            "predictions_attack.npy (10.2 MB/run) 在 results/runs/<run>/，由 .gitignore 排除，未入库。",
            "课程 s42–s44 的 predictions 直接复用服务器 work/runs/a9_curriculum（与 8.1.16 同一次训练）。",
            "对照（固定 S=100 / base / S=250）来自 experiments/04_server_overnight/results/p345_*.json，未复制数据。",
            "服务器驱动 NVML mismatch，训练用 LD_LIBRARY_PATH=/tmp/nv178（580.178 用户态库）。",
        ],
    }
    dest = HERE / "manifests/manifest.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{dest}: {out['files_total']} files / {out['files_bytes']/1e6:.1f} MB; "
          f"remote models {len(out['archived_models']['runs'])}")


if __name__ == "__main__":
    main()
