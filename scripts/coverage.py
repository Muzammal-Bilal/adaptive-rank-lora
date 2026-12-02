"""Show which cells of each grid have a record on disk, and what is still missing."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from run_grid import DEFAULT_SEEDS, GRIDS, result_path  # noqa: E402

METHODS = ("lora", "adalora", "arlora")


def main() -> int:
    have = {p.name for p in (ROOT / "results" / "runs").glob("*.json")}

    core = Counter()
    for name in have:
        bits = name[: -len(".json")].split("_")
        if len(bits) >= 2:
            core[(bits[0], bits[1])] += 1

    tasks = sorted({t for t, _ in core})
    print(f"{'task':9s}" + "".join(f"{m:>10s}" for m in METHODS))
    for t in tasks:
        print(f"{t:9s}" + "".join(f"{core.get((t, m), 0):10d}" for m in METHODS))
    print(f"\n{len(have)} records on disk\n")

    print(f"{'grid':9s}{'done':>7s}{'total':>7s}  missing")
    for grid, fn in GRIDS.items():
        cfgs = list(fn(DEFAULT_SEEDS))
        miss = [result_path(c).name for c in cfgs if result_path(c).name not in have]
        done = len(cfgs) - len(miss)
        eg = f"  e.g. {miss[0]}" if miss else ""
        print(f"{grid:9s}{done:7d}{len(cfgs):7d}  {len(miss):4d}{eg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
