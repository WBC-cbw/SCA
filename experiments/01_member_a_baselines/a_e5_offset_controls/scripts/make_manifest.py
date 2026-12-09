#!/usr/bin/env python3
"""A-E5 manifest: local files, source checkpoints, datasets, prediction hashes."""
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
        if rel.startswith("manifests/") or p.suffix == ".npy" or p.name.startswith("predictions"):
            continue
        if any(part in SKIP_DIRS or part.startswith("matplotlib-") for part in p.parts):
            continue
        yield rel, p


def main():
    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    files = [{"path": rel, "bytes": p.stat().st_size, "sha256": sha256(p)}
             for rel, p in iter_files(HERE)]
    remote = json.loads((HERE / "manifests/remote_models.json").read_text(encoding="utf-8"))
    remote_hash_path = HERE / "manifests/remote_hashes_c2_lambda0.json"
    remote_hashes = json.loads(remote_hash_path.read_text(encoding="utf-8")) if remote_hash_path.exists() else {"items": []}
    data_dir = Path("D:/sca_project/CDPA_data/XMEGA")
    datasets = []
    for p in sorted(data_dir.glob("device*_dataset.zip")):
        datasets.append({"name": p.name, "path": str(p), "bytes": p.stat().st_size,
                         "sha256": sha256(p)})
    ascad = Path("D:/sca_project/ASCAD_data/ASCAD.h5")
    if ascad.exists():
        datasets.append({"name": ascad.name, "path": str(ascad), "bytes": ascad.stat().st_size,
                         "sha256": sha256(ascad)})
    preds = []
    for pp in sorted((HERE / "results/runs").glob("*/predictions_attack.npy")):
        preds.append({"run": pp.parent.name, "bytes": pp.stat().st_size,
                      "sha256": sha256(pp)})
    remote_items = remote_hashes.get("items", [])
    with (HERE / "manifests/remote_artifact_hashes.csv").open("w", newline="", encoding="utf-8") as f:
        f.write("category,path,bytes,sha256\n")
        for r in remote_items:
            f.write(f"{r['category']},{r['path']},{r['bytes']},{r['sha256']}\n")
    with (HERE / "manifests/prediction_hashes.csv").open("w", newline="", encoding="utf-8") as f:
        f.write("run,bytes,sha256\n")
        for r in preds:
            f.write(f"{r['run']},{r['bytes']},{r['sha256']}\n")
    out = {
        "experiment": "a_e5_offset_controls",
        "generated_at": now,
        "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "host": platform.node(),
        "files": files,
        "files_total": len(files),
        "files_bytes": sum(f["bytes"] for f in files),
        "archived_models": {
            "location": "GPU server /data/ai4sci4/uda_sca_2026/repo/outputs/models/a_e4 and a_e5_c2 (not in git)",
            "runs": remote.get("runs", []),
            "total_bytes": sum(m["bytes"] for m in remote.get("runs", [])),
        },
        "predictions": {"count": len(preds), "bytes": sum(p["bytes"] for p in preds),
                        "hashes_csv": "manifests/prediction_hashes.csv"},
        "remote_artifacts": {
            "location": "GPU server /data/ai4sci4/uda_sca_2026/repo (not in git)",
            "count": len(remote_items),
            "bytes": sum(r["bytes"] for r in remote_items),
            "categories": {c: sum(1 for r in remote_items if r["category"] == c) for c in sorted({r["category"] for r in remote_items})},
            "hashes_csv": "manifests/remote_artifact_hashes.csv",
        },
        "datasets": datasets,
        "notes": [
            "A-E5 新增 38 个训练 run：C1 12 个 CDPA-MMD（device05-08）、C2 3-seed 6 个源模型 + 6 个 CDPA-MMD、C2 5-seed 4 个源模型 + 4 个 CDPA-MMD、λ=0 6 个；C1/λ=0 不保存 ckpt，predictions_attack.npy 保留用于 step1 复核，已由 .gitignore 排除。",
            "A-E4 的 3 个源 ckpt 被复用；C2 的 10 个源模型 ckpt（3-seed 6 个 + 5-seed 4 个）存在服务器 outputs/models/a_e5_c2/，sha256 见 remote_artifact_hashes.csv。",
            "72 个 C1 控制、120 个 A3 单轨迹抽样与本轮 240 个 followup 单轨迹抽样都是推理，不产生训练 ckpt；240 次只保存逐 draw 指标（results/followup/*.csv|json），不保存 240 个预测矩阵；已有 mean1/MMD 预测哈希见 prediction_hashes.csv。",
            "XMEGA 8 个 zip 与 ASCAD.h5 是外部数据，不进 Git；此处只记路径、字节数与 SHA256。",
            "服务器 NVML mismatch；运行需 export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu。",
            "A-E4 的 target_mean_control.py docstring 写“逐点均值”，实际为全局标量；A-E5 已在 README 8.1.2 与 reports/a1_audit_mean_control.md 更正，不修改 A-E4 已提交数值。",
            "C2 新增 10 个源模型 ckpt（424.5 MB each）与 10 个 CDPA-MMD；λ=0 新增 6 个 run（不保存 ckpt）。C2/λ=0 的 predictions 与 C2 源模型 sha256 见 remote_artifact_hashes.csv；本地只保留 CSV/JSON/图/报告，不保存大预测矩阵。",
            "c2_curves_full.json.gz 是 120 次 mean1 抽样的原始曲线压缩包（约 0.7 MB）；c2_curves.json 只保留绘图所需的聚合曲线与逐 seed 方法曲线。c2_reverse_5seed/c2_curves.json.gz 是 5-seed 的 20 条方法曲线 + 100-draw mean1 聚合曲线（原 JSON 23.2 MB，压缩后约 1.1 MB）。",
        ],
    }
    dest = HERE / "manifests/manifest.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{dest}: {out['files_total']} files / {out['files_bytes']/1e6:.1f} MB; "
          f"predictions {len(preds)}; datasets {len(datasets)}")


if __name__ == "__main__":
    main()
