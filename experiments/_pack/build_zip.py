# -*- coding: utf-8 -*-
import hashlib, zipfile, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXP  = REPO / "experiments"
PACK = EXP / "_pack"
STAMP = "2026-12-06"
OUT = REPO / "outputs" / "archives" / ("sca_experiments_summary_" + STAMP + ".zip")
OUT.parent.mkdir(parents=True, exist_ok=True)

EXCL_DIR = {"__pycache__", ".mplconfig", "_pack"}
EXCL_SUF = {".npy", ".npz", ".h5", ".pt", ".pid", ".pyc"}

def skip(p, relparts):
    if any(part in EXCL_DIR or part.startswith("matplotlib-") for part in relparts):
        return True
    return p.suffix.lower() in EXCL_SUF

def sha12(p, h=None):
    d = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            d.update(chunk)
    return d.hexdigest()[:12]

def collect(root, prefix):
    out = []
    if not root.exists(): return out
    for p in sorted(root.rglob("*")):
        if not p.is_file(): continue
        rel = p.relative_to(root)
        if skip(p, rel.parts): continue
        out.append((p, prefix + "/" + rel.as_posix()))
    return out

items = collect(EXP, "experiments")
extra = []
for name in ("新人规划.md", "主方法.md", "datasets_and_links.md"):
    p = REPO / "docs" / "research" / name
    if p.exists(): extra.append((p, "docs/research/" + name))
for name in ("README.md",):
    p = REPO / name
    if p.exists(): extra.append((p, name))
items += extra
for _n in ("build_md.py", "build_zip.py"):
    _p = PACK / _n
    if _p.exists(): items.append((_p, "experiments/_pack/" + _n))

total = sum(p.stat().st_size for p, _ in items)
print("files=", len(items), "raw MB=%.1f" % (total / 1048576.0))

readme = (PACK / "ALL_EXPERIMENTS_SUMMARY.md").read_text(encoding="utf-8")

idx = ["# FILE INDEX", "",
       "root = sca_experiments_summary_%s/" % STAMP,
       "files = %d, raw = %.1f MB" % (len(items), total / 1048576.0),
       "sha256 只列前 12 位，用于校验完整性。", "",
       "| # | 文件 | 字节 | sha256[:12] |", "|---|---|---|---|"]
for i, (p, arc) in enumerate(items, 1):
    idx.append("| %d | %s | %d | %s |" % (i, arc, p.stat().st_size, sha12(p)))
idx.append("")
index_text = "\n".join(idx)
(PACK / "FILE_INDEX.md").write_text(index_text, encoding="utf-8")

base = "sca_experiments_summary_" + STAMP + "/"
with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    z.writestr(base + "README_FIRST.md", readme)
    z.writestr(base + "FILE_INDEX.md", index_text)
    for p, arc in items:
        z.write(p, base + arc)
print("ZIP", OUT)
print("ZIP MB=%.1f" % (OUT.stat().st_size / 1048576.0))
