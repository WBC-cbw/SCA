#!/usr/bin/env python3
"""A-E5 C2 5-seed stage runner.

Reuses 21/22/23 unchanged, but redirects their output directory to
results/c2_reverse_5seed. Only seeds 45/46 are trained here; old 42/43/44
artifacts remain read-only in results/c2_reverse.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
C5 = HERE.parent / "results" / "c2_reverse_5seed"
C5.mkdir(parents=True, exist_ok=True)


def load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("source", "mmd", "controls"):
        raise SystemExit("usage: 34_c2_5seed_stage.py {source|mmd|controls} [args...]")
    stage = sys.argv[1]
    rest = sys.argv[2:]
    if stage == "source":
        mod = load("c2_5seed_source", "21_train_c2_source.py")
        mod.C2 = C5
        sys.argv = ["21_train_c2_source.py"] + rest
        mod.main()
    elif stage == "mmd":
        mod = load("c2_5seed_mmd", "22_train_c2_mmd.py")
        mod.C2 = C5
        sys.argv = ["22_train_c2_mmd.py"] + rest
        mod.main()
    else:
        mod = load("c2_5seed_controls", "23_c2_controls.py")
        mod.C2 = C5
        sys.argv = ["23_c2_controls.py"] + rest
        mod.main()


if __name__ == "__main__":
    main()
