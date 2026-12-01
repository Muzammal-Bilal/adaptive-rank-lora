"""Exercise aggregate -> figures -> paper on synthetic run records.

This is a plumbing test, not an experiment. It writes fake records into a scratch
directory, runs the real analysis and document pipeline against them, and reports
whether anything crashes or silently drops data. It never touches results/ and its
output is never used in the paper, so there is no route by which a synthetic number
can reach the manuscript.

    python scripts/dryrun_pipeline.py
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arlora.data import TASKS  # noqa: E402

METHODS = ["lora", "adalora", "arlora"]
TASKS_CORE = ["cb", "rte", "mrpc", "stsb", "cola", "wic", "boolq"]
SEEDS = [1, 2, 3, 4, 5]
ABLATIONS = ["sensitivity", "erank_x_sens", "nuclear", "depth", "uniform",
             "rmin1", "alphafixed", "probe8", "probe16", "probe32", "hw0", "hw100"]


def fake_record(task: str, method: str, seed: int, rng: random.Random,
                tag: str = "", train_n: int | None = None, r_ref: int = 8) -> dict:
    spec = TASKS[task]
    # Metrics are stored as 0-1 fractions, exactly as compute_metrics returns them.
    base = {"cb": 0.82, "rte": 0.76, "mrpc": 0.88, "stsb": 0.89,
            "cola": 0.62, "wic": 0.69, "boolq": 0.76}[task]
    if train_n:
        base -= 12.0 / train_n
    score = base + rng.gauss(0, 0.012)
    n_mod = 72
    alloc = {f"encoder.layer.{i}.att.{k}": max(2, int(rng.gauss(8, 3)))
             for i in range(12) for k in ["q", "k", "v", "o", "f1", "f2"]}
    return {
        "config": {
            "task": task, "method": method, "seed": seed, "tag": tag,
            "model_name": "microsoft/deberta-v3-base", "r_ref": r_ref,
            "train_n": train_n, "probe_signal": "erank", "r_min": 2,
            "alpha_mode": "proportional", "epochs": spec.epochs,
            "lr": 5e-4, "probe_batches": 64, "alpha_ref": 16,
        },
        "test_metrics": {spec.metric: score},
        "dev_metrics": {spec.metric: score + rng.gauss(0, 0.8)},
        "primary": score,
        "adapter_params": 1_327_104 * r_ref // 8,
        "allocation": alloc if method == "arlora" else None,
        "eranks": {k: rng.uniform(2, 500) for k in list(alloc)[:n_mod]}
        if method == "arlora" else None,
        "probe_seconds": 11.0 if method == "arlora" else 0.0,
        "train_seconds": {"lora": 300.0, "adalora": 372.0, "arlora": 300.0}[method],
        "peak_memory_mb": {"lora": 4100.0, "adalora": 4620.0, "arlora": 4105.0}[method],
        "steps": 500,
        "diverged": False,
        "notes": "SYNTHETIC - plumbing test only",
        "extra": {},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the scratch directory")
    args = ap.parse_args()

    scratch = Path(tempfile.mkdtemp(prefix="arlora-dryrun-"))
    runs = scratch / "runs"
    runs.mkdir(parents=True)
    rng = random.Random(0)

    n = 0

    def write(rec: dict, name: str):
        nonlocal n
        (runs / f"{name}.json").write_text(json.dumps(rec), encoding="utf-8")
        n += 1

    for t in TASKS_CORE:                                    # core grid
        for m in METHODS:
            for s in SEEDS:
                write(fake_record(t, m, s, rng), f"{t}_{m}_s{s}")
    for t in ["cb", "rte", "mrpc", "stsb", "cola", "wic"]:   # fixed-rank sweep
        for r in (2, 4, 16):
            for s in (1, 2):
                write(fake_record(t, "lora", s, rng, tag=f"r{r}", r_ref=r),
                      f"{t}_lora_r{r}_s{s}")
    for t in ["cb", "rte", "cola"]:                          # low-data curves
        for m in METHODS:
            for nn in (250, 500, 1000, 2000):
                for s in (1, 2, 3):
                    write(fake_record(t, m, s, rng, tag=f"n{nn}", train_n=nn),
                          f"{t}_{m}_n{nn}_s{s}")
    for t in ["cb", "rte", "cola"]:                          # ablations
        for tag in ABLATIONS:
            for s in (1, 2):
                write(fake_record(t, "arlora", s, rng, tag=tag), f"{t}_abl_{tag}_s{s}")

    # the probe records the facade reads for Section 5.1
    probe_src = ROOT / "results" / "probe"
    if probe_src.exists():
        shutil.copytree(probe_src, scratch / "probe")

    print(f"synthesised {n} records in {scratch}\n")

    steps = [
        ("aggregate", [sys.executable, "scripts/aggregate.py",
                       "--run-dir", str(runs), "--out-dir", str(scratch)]),
        ("figures", [sys.executable, "scripts/make_figures.py", "--results", str(scratch),
                     "--figures", str(scratch / "figures"),
                     "--tables", str(scratch / "tables")]),
        ("paper", [sys.executable, "scripts/build_paper.py", "--results", str(scratch),
                   "--out", str(scratch / "dryrun.docx")]),
    ]
    failed = 0
    for name, cmd in steps:
        print(f"--- {name} " + "-" * (60 - len(name)))
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        out = (proc.stdout + proc.stderr).strip()
        print(out[-2500:] if out else "(no output)")
        if proc.returncode != 0:
            failed += 1
            print(f"*** {name} exited {proc.returncode}")
        print()

    doc = scratch / "dryrun.docx"
    if doc.exists():
        audit = subprocess.run(
            [sys.executable, "scripts/audit_paper.py", "--doc", str(doc)],
            cwd=ROOT, capture_output=True, text=True)
        print(audit.stdout.strip())
        failed += audit.returncode != 0

    if args.keep:
        print(f"\nscratch kept at {scratch}")
    else:
        shutil.rmtree(scratch, ignore_errors=True)
    print("\nDRY RUN OK" if not failed else f"\nDRY RUN FAILED ({failed} stage(s))")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
