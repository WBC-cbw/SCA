#!/usr/bin/env python3
"""Flatten results_aug/permutation_aug.json into a CSV used by README 8.1.14-3."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
SRC = HERE / "results_aug" / "permutation_aug.json"
OUT = HERE / "results_aug" / "table_aug_permutation.csv"

cols = ["run", "shift", "original_first", "original_stable", "perm_first_median",
        "perm_stable_median", "frac_perm_reach_zero", "n_perm", "perm_first", "perm_stable"]


def main():
    d = json.loads(SRC.read_text(encoding="utf-8"))
    lines = [",".join(cols)]
    for run, r in d.items():
        if r.get("original_first") is None:
            lines.append(f'{run},{r.get("shift")},,,,,,{r.get("note","")},')
            continue
        lines.append(",".join([
            run, r["shift"], str(r["original_first"]), str(r["original_stable"]),
            f'{r["perm_first_median"]:.0f}', f'{r["perm_stable_median"]:.0f}',
            f'{r["frac_perm_reach_zero"]:.2f}', str(r["n_perm"]),
            " ".join(str(x) for x in r["perm_first"]),
            " ".join(str(x) for x in r["perm_stable"]),
        ]))
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[perm-table] {len(lines)-1} runs -> {OUT}")


if __name__ == "__main__":
    main()
