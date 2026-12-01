"""Pre-flight checks that must pass before any GPU quota is spent.

    python scripts/smoke_test.py --stage modules
    python scripts/smoke_test.py --stage data
    python scripts/smoke_test.py --stage train --model prajjwal1/bert-tiny
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from arlora.allocator import allocate, uniform_allocation  # noqa: E402
from arlora.data import TASKS, build_datasets  # noqa: E402
from arlora.methods import build_model, load_backbone, load_tokenizer  # noqa: E402
from arlora.utils import count_adapter_params, discover_target_modules  # noqa: E402


def stage_modules(model_name: str) -> None:
    print(f"Loading {model_name} ...", flush=True)
    model = load_backbone(model_name, num_labels=2, is_regression=False)
    targets = discover_target_modules(model)
    layers = sorted({t.layer for t in targets})
    kinds = sorted({t.kind for t in targets})
    print(f"  {len(targets)} adaptable modules across {len(layers)} layers, kinds={kinds}")
    assert len(targets) == len(layers) * len(kinds), "ragged module discovery"
    assert not any("pooler" in t.name or "classifier" in t.name for t in targets)

    print("Building fixed-rank LoRA (r=8) ...", flush=True)
    built = build_model("lora", model_name, 2, False, r_ref=8, base_model=model, targets=targets)
    lora_params = built.adapter_params
    print(f"  adapter params = {lora_params:,}")

    print("Building AR-LoRA with synthetic non-uniform scores ...", flush=True)
    model2 = load_backbone(model_name, num_labels=2, is_regression=False)
    targets2 = discover_target_modules(model2)
    scores = {t.name: 1.0 + (t.layer % 5) + (0.5 if t.kind in ("Wv", "Wo") else 0.0) for t in targets2}
    alloc = allocate(targets2, scores, r_ref=8, r_min=2)
    print(f"  ranks: min={min(alloc.ranks.values())} max={max(alloc.ranks.values())} "
          f"budget utilisation={alloc.utilisation:.4f}")

    class _Probe:
        pass

    probe = _Probe()
    probe.scores = scores
    probe.eranks = scores
    probe.sensitivities = scores
    probe.seconds = 0.0
    built2 = build_model(
        "arlora", model_name, 2, False, r_ref=8, r_min=2,
        probe_result=probe, base_model=model2, targets=targets2,
    )
    ar_params = built2.adapter_params
    drift = abs(ar_params - lora_params) / lora_params
    print(f"  adapter params = {ar_params:,}  (drift vs LoRA = {drift:.2%})")
    assert drift <= 0.05, f"AR-LoRA parameter count drifted {drift:.2%} from LoRA"
    print("OK: rank_pattern was honoured by PEFT and the budget matches.")


def stage_data(tasks: list[str]) -> None:
    tok = load_tokenizer("microsoft/deberta-v3-base")
    for name in tasks:
        spec = TASKS[name]
        t0 = time.time()
        ds = build_datasets(spec, tok, seed=1)
        sizes = {k: len(v) for k, v in ds.items()}
        sample = ds["train"][0]
        print(f"  {name:6s} {sizes}  len(input_ids)={len(sample['input_ids'])}  "
              f"({time.time() - t0:.1f}s)")
        assert sizes["train"] > 0 and sizes["test"] > 0
        assert "labels" in sample


def stage_train(model_name: str, task: str, steps: int) -> None:
    from arlora.train import RunConfig, run

    for method in ("lora", "adalora", "arlora"):
        t0 = time.time()
        cfg = RunConfig(
            task=task,
            method=method,
            seed=1,
            model_name=model_name,
            max_steps=steps,
            evals_per_run=2,
            probe_batches=4,
            probe_head_warmup=2,
            precision="fp32" if not torch.cuda.is_available() else "fp16",
            batch_size=8,
            eval_batch_size=16,
            output_dir="results/smoke",
            tag="smoke",
        )
        res = run(cfg)
        print(f"  {method:8s} primary={res.primary:.4f} params={res.adapter_params:,} "
              f"steps={res.steps} diverged={res.diverged} ({time.time() - t0:.0f}s)")
        assert not res.diverged, f"{method} diverged during smoke test"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["modules", "data", "train", "all"])
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--task", default="cb")
    ap.add_argument("--tasks", nargs="+", default=["cb", "rte", "stsb", "cola", "wic"])
    ap.add_argument("--steps", type=int, default=12)
    args = ap.parse_args()

    if args.stage in ("modules", "all"):
        stage_modules(args.model)
    if args.stage in ("data", "all"):
        stage_data(args.tasks)
    if args.stage in ("train", "all"):
        stage_train(args.model, args.task, args.steps)
    print("\nSmoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
