"""Compute each task's constant-predictor score on the split used as test.

A fine-tuning run that fails to learn does not produce a random score: it falls to
the best constant prediction, and every seed that fails lands on exactly the same
number. Without this reference those runs are indistinguishable from genuine
results and would be averaged into the comparison as if they were.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arlora.data import TASKS, _load_raw  # noqa: E402
from arlora.metrics import compute_metrics  # noqa: E402


def main() -> int:
    out = {}
    for name, spec in TASKS.items():
        try:
            labels = np.array(_load_raw(spec)["validation"]["label"])
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"{name:6s} skipped: {type(exc).__name__}: {exc}")
            continue
        if spec.is_regression:
            preds = np.full(len(labels), float(np.mean(labels)))
        else:
            counts = np.bincount(labels.astype(int), minlength=spec.num_labels)
            preds = np.full(len(labels), int(counts.argmax()))
        m = compute_metrics(name, preds, labels, spec.is_regression)
        out[name] = {"primary": float(m[spec.metric]), "metric": spec.metric,
                     "n_test": int(len(labels))}
        print(f"{name:6s} {spec.metric:9s} constant predictor = "
              f"{out[name]['primary'] * 100:.2f}  (n={len(labels)})")

    dest = ROOT / "results" / "majority_baselines.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
