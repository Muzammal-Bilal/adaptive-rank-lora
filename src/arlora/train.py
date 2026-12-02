"""Training and evaluation harness shared by every method.

A manual loop is used rather than ``Trainer`` because AdaLoRA's budget allocator has
to read unscaled gradients between ``optimizer.step()`` and ``zero_grad()``.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding, get_linear_schedule_with_warmup

from .data import TASKS, build_datasets
from .methods import build_model, load_backbone, load_tokenizer
from .metrics import compute_metrics
from .probe import GRADIENT_FREE_SIGNALS, ProbeResult, heuristic_scores, run_probe
from .utils import count_adapter_params, discover_target_modules, pick_device, set_seed


@dataclass
class RunConfig:
    task: str
    method: str
    seed: int = 42
    model_name: str = "microsoft/deberta-v3-base"
    r_ref: int = 8
    alpha_ref: int = 16
    r_min: int = 2
    r_max: int | None = None
    alpha_mode: str = "proportional"
    probe_signal: str = "erank"
    probe_batches: int = 64
    probe_batch_size: int = 8
    probe_head_warmup: int = 20
    lr: float = 5e-4
    head_lr: float | None = None
    epochs: int | None = None
    batch_size: int | None = None
    eval_batch_size: int = 64
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    grad_clip: float = 1.0
    dropout: float = 0.0
    train_n: int | None = None
    max_steps: int | None = None
    evals_per_run: int = 10
    precision: str = "fp16"  # fp16 | fp32
    tag: str = ""
    output_dir: str = "results/runs"


@dataclass
class RunResult:
    config: dict
    test_metrics: dict
    dev_metrics: dict
    primary: float
    adapter_params: int
    allocation: dict | None = None
    eranks: dict | None = None
    probe_seconds: float = 0.0
    train_seconds: float = 0.0
    peak_memory_mb: float = 0.0
    steps: int = 0
    diverged: bool = False
    notes: str = ""
    extra: dict = field(default_factory=dict)


def _make_loader(ds, collator, batch_size, shuffle, seed=None):
    gen = None
    if shuffle and seed is not None:
        gen = torch.Generator().manual_seed(seed)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collator, generator=gen, drop_last=False
    )


@torch.no_grad()
def evaluate(model, loader, device, task, is_regression, amp_dtype):
    model.eval()
    preds, labels = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        y = batch.pop("labels")
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(**batch).logits
        preds.append(logits.float().cpu())
        labels.append(y.cpu())
    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()
    return compute_metrics(task, preds, labels, is_regression)


def run(cfg: RunConfig) -> RunResult:
    spec = TASKS[cfg.task]
    device = pick_device()
    set_seed(cfg.seed)

    use_amp = cfg.precision == "fp16" and device.type == "cuda"
    amp_dtype = torch.float16 if use_amp else None

    tokenizer = load_tokenizer(cfg.model_name)
    ds = build_datasets(spec, tokenizer, seed=cfg.seed, train_n=cfg.train_n)
    collator = DataCollatorWithPadding(tokenizer, return_tensors="pt")

    batch_size = cfg.batch_size or spec.batch_size
    epochs = cfg.epochs or spec.epochs
    train_loader = _make_loader(ds["train"], collator, batch_size, True, cfg.seed)
    dev_loader = _make_loader(ds["inner_dev"], collator, cfg.eval_batch_size, False)
    test_loader = _make_loader(ds["test"], collator, cfg.eval_batch_size, False)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = cfg.max_steps or steps_per_epoch * epochs

    base = load_backbone(cfg.model_name, spec.num_labels, spec.is_regression)
    targets = discover_target_modules(base)

    probe_result = None
    probe_seconds = 0.0
    if cfg.method == "arlora":
        if cfg.probe_signal in GRADIENT_FREE_SIGNALS:
            probe_result = ProbeResult(
                scores=heuristic_scores(targets, cfg.probe_signal), eranks={}, sensitivities={}
            )
        else:
            # The probe backpropagates in fp32, outside the Trainer's mixed-precision
            # path, so its activations cost roughly twice what a training step does.
            # On the longest sequences that is enough to exhaust a 16 GB card. Smaller
            # batches cost proportionally less memory and change nothing: the probe
            # accumulates 1/N-scaled gradients, so splitting the same examples across
            # more batches yields the identical mean gradient.
            probe_bs = min(batch_size, cfg.probe_batch_size)
            split = max(1, batch_size // probe_bs)
            probe_loader = _make_loader(ds["train"], collator, probe_bs, True, cfg.seed + 1)
            probe_result = run_probe(
                base,
                probe_loader,
                targets,
                device,
                n_batches=min(cfg.probe_batches, steps_per_epoch * 4) * split,
                signal=cfg.probe_signal,
                head_warmup_steps=cfg.probe_head_warmup,
            )
            probe_seconds = probe_result.seconds
            # The probe trained the head, so restore a pristine backbone for training.
            base = load_backbone(cfg.model_name, spec.num_labels, spec.is_regression)
            targets = discover_target_modules(base)

    built = build_model(
        cfg.method,
        cfg.model_name,
        spec.num_labels,
        spec.is_regression,
        r_ref=cfg.r_ref,
        alpha_ref=cfg.alpha_ref,
        dropout=cfg.dropout,
        r_min=cfg.r_min,
        r_max=cfg.r_max,
        alpha_mode=cfg.alpha_mode,
        probe_result=probe_result,
        targets=targets,
        base_model=base,
        total_steps=total_steps,
    )
    model = built.model.to(device)

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if any(k in name for k in ("bias", "LayerNorm", "layer_norm")) else decay).append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(cfg.warmup_ratio * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    eval_every = max(1, total_steps // max(1, cfg.evals_per_run))
    best_primary = -math.inf
    best_state = None
    best_dev: dict = {}
    diverged = False
    notes = ""

    start = time.time()
    step = 0
    model.train()
    done = False
    while not done:
        for batch in train_loader:
            if step >= total_steps:
                done = True
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                loss = model(**batch).loss

            if not torch.isfinite(loss):
                diverged = True
                notes = f"Non-finite loss at step {step}."
                done = True
                break

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if cfg.method == "adalora":
                # Must run before zero_grad: the allocator scores unscaled gradients.
                model.base_model.update_and_allocate(step)
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % eval_every == 0 or step == total_steps:
                m = evaluate(model, dev_loader, device, cfg.task, spec.is_regression, amp_dtype)
                if m[spec.metric] > best_primary:
                    best_primary = m[spec.metric]
                    best_dev = m
                    best_state = copy.deepcopy(
                        {k: v.detach().cpu() for k, v in model.state_dict().items() if v.dtype.is_floating_point}
                    )
                model.train()

    train_seconds = time.time() - start
    peak_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0

    if best_state is not None and not diverged:
        model.load_state_dict(best_state, strict=False)
    test_metrics = (
        evaluate(model, test_loader, device, cfg.task, spec.is_regression, amp_dtype)
        if not diverged
        else {spec.metric: float("nan")}
    )

    extra = dict(built.info)
    if cfg.method == "adalora":
        extra["effective_ranks"] = _adalora_effective_ranks(model)
    if probe_result is not None:
        extra["probe_signal"] = cfg.probe_signal

    result = RunResult(
        config=asdict(cfg),
        test_metrics=test_metrics,
        dev_metrics=best_dev,
        primary=float(test_metrics.get(spec.metric, float("nan"))),
        adapter_params=built.adapter_params if cfg.method != "full" else count_adapter_params(model),
        allocation=(
            {k.split(".", 1)[-1]: v for k, v in built.allocation.ranks.items()}
            if built.allocation
            else None
        ),
        eranks=(
            {k.split(".", 1)[-1]: round(v, 4) for k, v in probe_result.eranks.items()}
            if probe_result and probe_result.eranks
            else None
        ),
        probe_seconds=probe_seconds,
        train_seconds=train_seconds,
        peak_memory_mb=peak_mb,
        steps=step,
        diverged=diverged,
        notes=notes,
        extra=extra,
    )
    _save(result, cfg)
    return result


def _adalora_effective_ranks(model) -> dict[str, int]:
    """Count surviving singular values so AdaLoRA's realised budget is observable."""
    out = {}
    for name, module in model.named_modules():
        if hasattr(module, "lora_E"):
            for adapter in module.lora_E:
                e = module.lora_E[adapter]
                out[name.split(".", 1)[-1]] = int((e.detach().abs() > 1e-8).sum())
    return out


def _save(result: RunResult, cfg: RunConfig) -> Path:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{cfg.task}_{cfg.method}_r{cfg.r_ref}_s{cfg.seed}"
    if cfg.train_n:
        stem += f"_n{cfg.train_n}"
    if cfg.tag:
        stem += f"_{cfg.tag}"
    path = out_dir / f"{stem}.json"
    path.write_text(json.dumps(asdict(result), indent=2, default=float), encoding="utf-8")
    return path
