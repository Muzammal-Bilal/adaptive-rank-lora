"""One line per run record: what was measured and what it cost."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", default="results/runs")
args = ap.parse_args()

rows = []
for path in sorted(Path(args.run_dir).glob("*.json")):
    r = json.loads(path.read_text(encoding="utf-8"))
    c = r["config"]
    total = r["train_seconds"] + r["probe_seconds"]
    rows.append((c["task"], c["method"], c["seed"], c.get("tag", ""), r["primary"],
                 r["train_seconds"], r["probe_seconds"], total, r["steps"],
                 r["peak_memory_mb"], r["diverged"]))

if not rows:
    raise SystemExit(f"no run records in {args.run_dir}")

print(f"{'task':6s} {'method':8s} {'seed':>4s} {'tag':8s} {'score':>7s} "
      f"{'train_s':>8s} {'probe_s':>7s} {'total_s':>8s} {'steps':>6s} {'mem_MB':>7s} div")
for t, m, s, tag, p, tr, pr, tot, st, mem, dv in rows:
    print(f"{t:6s} {m:8s} {s:>4d} {tag:8s} {p:7.4f} {tr:8.1f} {pr:7.1f} {tot:8.1f} "
          f"{st:6d} {mem:7.0f} {'YES' if dv else ''}")

by_task_method = defaultdict(list)
for t, m, _, _, _, _, _, tot, _, _, _ in rows:
    by_task_method[(t, m)].append(tot)

print(f"\n{len(rows)} runs, {sum(r[7] for r in rows) / 3600:.2f} GPU-hours total")
print(f"\n{'task':6s} {'method':8s} {'runs':>5s} {'mean_s':>8s} {'mean_min':>9s}")
for (t, m), v in sorted(by_task_method.items()):
    print(f"{t:6s} {m:8s} {len(v):5d} {sum(v) / len(v):8.1f} {sum(v) / len(v) / 60:9.2f}")
