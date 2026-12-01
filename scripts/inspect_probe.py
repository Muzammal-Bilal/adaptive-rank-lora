"""Inspect the Stage 1 probe on a real task and dump the allocation it induces.

This is the motivating evidence for the method: if the gradient effective rank were
uniform across modules, any budget-preserving allocation would reduce to plain LoRA.
Writes results/probe/<model>_<task>.json, consumed by scripts/make_figures.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import DataCollatorWithPadding  # noqa: E402

from arlora.allocator import allocate  # noqa: E402
from arlora.data import TASKS, build_datasets  # noqa: E402
from arlora.methods import load_backbone, load_tokenizer  # noqa: E402
from arlora.probe import run_probe  # noqa: E402
from arlora.utils import discover_target_modules, pick_device, set_seed  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--task", default="rte")
    ap.add_argument("--probe-batches", type=int, default=16)
    ap.add_argument("--head-warmup", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--r-ref", type=int, default=8)
    ap.add_argument("--r-min", type=int, default=2)
    ap.add_argument("--out-dir", default="results/probe")
    args = ap.parse_args()

    set_seed(args.seed)
    spec = TASKS[args.task]
    device = pick_device()
    print(f"device={device} model={args.model} task={args.task}", flush=True)

    tok = load_tokenizer(args.model)
    ds = build_datasets(spec, tok, seed=args.seed)
    loader = DataLoader(
        ds["train"],
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=DataCollatorWithPadding(tok, return_tensors="pt"),
    )

    model = load_backbone(args.model, spec.num_labels, spec.is_regression)
    targets = discover_target_modules(model)
    print(f"probing {len(targets)} modules over {args.probe_batches} batches ...", flush=True)

    res = run_probe(
        model, loader, targets, device,
        n_batches=args.probe_batches,
        signal="erank",
        head_warmup_steps=args.head_warmup,
    )
    alloc = allocate(targets, res.scores, r_ref=args.r_ref, r_min=args.r_min)

    values = np.array([res.eranks[t.name] for t in targets])
    print(f"\nprobe took {res.seconds:.0f}s over {res.n_batches} batches")
    print(f"effective rank: min={values.min():.1f} max={values.max():.1f} "
          f"mean={values.mean():.1f} std={values.std():.1f} "
          f"dispersion={values.std() / values.mean():.3f}")

    by_kind = defaultdict(list)
    for t in targets:
        by_kind[t.kind].append((t.layer, res.eranks[t.name], alloc.ranks[t.name]))
    print(f"\n{'kind':5s} {'mean erank':>11s} {'mean rank':>10s} {'rank range':>12s}")
    for kind in ["Wq", "Wk", "Wv", "Wo", "Wf1", "Wf2"]:
        rows = by_kind[kind]
        er = np.mean([r[1] for r in rows])
        rk = [r[2] for r in rows]
        print(f"{kind:5s} {er:11.1f} {np.mean(rk):10.1f} {min(rk):6d}-{max(rk):<5d}")

    print(f"\n{'layer':5s} " + " ".join(f"{k:>5s}" for k in ["Wq", "Wk", "Wv", "Wo", "Wf1", "Wf2"]))
    for layer in sorted({t.layer for t in targets}):
        cells = []
        for kind in ["Wq", "Wk", "Wv", "Wo", "Wf1", "Wf2"]:
            match = [r for r in by_kind[kind] if r[0] == layer]
            cells.append(f"{match[0][2]:5d}" if match else "    -")
        print(f"{layer:5d} " + " ".join(cells))

    print(f"\nallocated ranks: min={min(alloc.ranks.values())} max={max(alloc.ranks.values())} "
          f"budget utilisation={alloc.utilisation:.4f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model.split('/')[-1]}_{args.task}"
    payload = {
        "model": args.model,
        "task": args.task,
        "probe_batches": res.n_batches,
        "probe_seconds": res.seconds,
        "modules": [
            {
                "name": t.peft_key,
                "layer": t.layer,
                "kind": t.kind,
                "in_features": t.in_features,
                "out_features": t.out_features,
                "erank": res.eranks[t.name],
                "sensitivity": res.sensitivities[t.name],
                "rank": alloc.ranks[t.name],
                "spectrum": res.spectra[t.name][:32],
            }
            for t in targets
        ],
        "dispersion": float(values.std() / values.mean()),
        "budget_utilisation": alloc.utilisation,
    }
    path = out_dir / f"{stem}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
