#!/usr/bin/env python3
"""Manifest: experiment files + S_est=200 checkpoints + reused B-E1 init + datasets."""
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
MODELS = REPO / "outputs/models/05_adaptive"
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
    models = []
    for run_dir in sorted(MODELS.glob("cdpa_*_augS200")):
        ck = run_dir / "ckpt.pt"
        if ck.exists():
            models.append({"run": run_dir.name, "path": str(ck), "bytes": ck.stat().st_size,
                           "sha256": sha256(ck)})
    init = []
    for seed in (42, 43, 44):
        p = B1_MODELS / f"cnn_s{seed}" / "ckpt.pt"
        if p.exists():
            init.append({"role": f"init_source_only_s{seed}", "path": str(p),
                         "bytes": p.stat().st_size, "sha256": sha256(p)})
    datasets = [{"name": k, "path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
                for k, p in DATASETS.items() if p.exists()]
    out = {
        "experiment": "05_adaptive_augmentation / a_sensitivity_auto_s",
        "generated_at": now,
        "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "host": platform.node(),
        "files": files,
        "files_total": len(files),
        "files_bytes": sum(f["bytes"] for f in files),
        "archived_models": {"root": str(MODELS), "runs": models,
                            "total_bytes": sum(m["bytes"] for m in models)},
        "reused_init": init,
        "datasets": datasets,
        "notes": [
            "predictions_attack.npy (10.2 MB/run) 保留在 results/<run>/，由 .gitignore 排除。",
            "ckpt.pt 归档到 outputs/models/05_adaptive/<run>/ckpt.pt（每 5 epoch 覆盖写）。",
            "S_est=200 规则在训练前写入 configs/a_sensitivity_auto_s.json，训练开始后未修改。",
            "对照档（S=100 5 seed / S=250 1 seed / 课程 3 seed）来自 experiments/04_server_overnight/results/p345_5seed.json，未重训。",
        ],
    }
    dest = HERE / "manifests/manifest.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"manifest: {len(files)} files / {out['files_bytes']/1e6:.1f} MB; "
          f"{len(models)} models / {out['archived_models']['total_bytes']/1e9:.2f} GB; "
          f"{len(init)} init; {len(datasets)} datasets -> {dest}")


if __name__ == "__main__":
    main()
