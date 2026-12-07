#!/usr/bin/env python3
"""Generate manifests/manifest.json for 06_integrated_paper (exclude predictions)."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "manifests"
SKIP_SUFFIX = {".npy", ".npz", ".pt", ".h5"}
SKIP_DIRS = {".mplconfig", "__pycache__"}

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    files = []
    for p in sorted(HERE.rglob("*")):
        if p.is_dir() or p.suffix in SKIP_SUFFIX:
            continue
        if any(part in SKIP_DIRS for part in p.parts) or "manifests" in p.parts:
            continue
        files.append({"path": str(p.relative_to(HERE)).replace("\\", "/"),
                      "bytes": p.stat().st_size, "sha256": sha256(p)})
    payload = {"root": str(HERE), "n_files": len(files),
               "total_bytes": sum(f["bytes"] for f in files),
               "note": "predictions/checkpoints excluded (local only); 146-run registry has their SHA-256",
               "files": files}
    OUT.mkdir(exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(files)} files / {payload['total_bytes']/1e6:.1f} MB")

if __name__ == "__main__":
    main()
