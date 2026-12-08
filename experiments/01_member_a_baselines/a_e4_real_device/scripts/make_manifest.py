#!/usr/bin/env python3
"""Manifest for A-E4: local files, remote checkpoints, XMEGA zips."""
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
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
        if rel.startswith("manifests/") or p.suffix == ".npy" or p.name.startswith("predictions") or any(
                part in SKIP_DIRS or part.startswith("matplotlib-") for part in parts):
            continue
        yield rel, p


def main():
    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    files = [{"path": rel, "bytes": p.stat().st_size, "sha256": sha256(p)}
             for rel, p in iter_files(HERE)]
    remote = json.loads((HERE / "manifests/remote_models.json").read_text(encoding="utf-8"))
    data_dir = Path("D:/sca_project/CDPA_data/XMEGA")
    datasets = []
    for p in sorted(data_dir.glob("device*_dataset.zip")):
        datasets.append({"name": p.name, "path": str(p), "bytes": p.stat().st_size,
                         "sha256": sha256(p)})
    out = {
        "experiment": "a_e4_real_device",
        "generated_at": now,
        "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "host": platform.node(),
        "files": files,
        "files_total": len(files),
        "files_bytes": sum(f["bytes"] for f in files),
        "archived_models": {
            "location": "GPU server /data/ai4sci4/uda_sca_2026/repo/outputs/models/a_e4 (not in git)",
            "runs": remote.get("runs", []),
            "total_bytes": sum(m["bytes"] for m in remote.get("runs", [])),
        },
        "datasets": datasets,
        "notes": [
            "predictions_attack.npy (5000x9 float32) 在 results/runs/<run>/，由 .gitignore 排除，未入库。",
            "source_s42/s43/s44 是仅有的 3 个归档 ckpt（各 424,484,593 B）；30 个适应 run 未保存 ckpt，只保留 predictions_attack.npy/run_meta/history，可重训。",
            "XMEGA 原始 zip 位于 D:/sca_project/CDPA_data/XMEGA，不进 Git；NPZ 缓存在 outputs/data/xmega_npz。",
            "服务器驱动 NVML mismatch，训练需 export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu。",
        ],
    }
    dest = HERE / "manifests/manifest.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{dest}: {out['files_total']} files / {out['files_bytes']/1e6:.1f} MB; "
          f"remote models {len(out['archived_models']['runs'])}; datasets {len(datasets)}")


if __name__ == "__main__":
    main()
