"""Stage 1: one-shot gradient probe and spectral-entropy effective rank.

The probe runs before any adapter exists. It accumulates the task gradient of each
adaptable weight matrix over a handful of batches and summarises each matrix by the
*intrinsic dimensionality* of that gradient rather than by its magnitude.

Prior adaptive-rank methods (AdaLoRA, ElaLoRA, GoRA) score a matrix with first-order
sensitivity ``|W * dL/dW|``, which answers "how much does this matrix matter?".
Rank allocation asks a different question - "how many independent directions does
this matrix need?" - and the effective rank of the gradient answers it directly and
is invariant to the scale of the gradient.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .utils import TargetModule

SIGNALS = ("erank", "sensitivity", "erank_x_sens", "nuclear", "uniform", "depth")

# Signals that need no gradients at all, so the probe can be skipped entirely.
GRADIENT_FREE_SIGNALS = ("uniform", "depth")


@dataclass
class ProbeResult:
    scores: dict[str, float]  # module name -> allocation signal
    eranks: dict[str, float]
    sensitivities: dict[str, float]
    spectra: dict[str, list[float]] = field(default_factory=dict)
    n_batches: int = 0
    seconds: float = 0.0


def effective_rank(singular_values: torch.Tensor) -> float:
    """Exponential Shannon entropy of the normalised singular-value spectrum.

    Roy and Vetterli (2007). Returns a value in [1, min(m, n)].
    """
    s = singular_values[singular_values > 0]
    if s.numel() == 0:
        return 1.0
    # Discard values at the numerical noise floor of the decomposition.
    s = s[s > s.max() * torch.finfo(s.dtype).eps * max(s.numel(), 1)]
    if s.numel() <= 1:
        return 1.0
    p = s / s.sum()
    entropy = -(p * p.log()).sum()
    return float(entropy.exp())


@torch.no_grad()
def _zero_grads(params: list[torch.Tensor]) -> None:
    for p in params:
        p.grad = None


def run_probe(
    model: nn.Module,
    loader: DataLoader,
    targets: list[TargetModule],
    device: torch.device,
    n_batches: int = 64,
    signal: str = "erank",
    head_warmup_steps: int = 20,
    head_lr: float = 1e-3,
    keep_spectrum: int = 64,
) -> ProbeResult:
    """Accumulate task gradients and convert them into per-module allocation scores.

    The classification head is randomly initialised, so its gradient is pure noise at
    step zero and would contaminate the encoder gradients. ``head_warmup_steps`` first
    trains the head alone, with the encoder frozen, before the probe is taken.
    """
    import time

    start = time.time()
    model.to(device)
    by_name = dict(model.named_modules())
    target_weights = [by_name[t.name].weight for t in targets]
    head_params = [p for n, p in model.named_parameters() if _is_head(n)]

    if head_warmup_steps > 0 and head_params:
        _warmup_head(model, loader, head_params, device, head_warmup_steps, head_lr)

    # Only the adapted matrices need to retain gradients during the probe itself.
    original_flags = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    for w in target_weights:
        w.requires_grad_(True)

    model.train()
    _zero_grads(target_weights)
    used = 0
    for batch in loader:
        if used >= n_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(**batch).loss
        # Gradients accumulate across batches, giving the mean after scaling by 1/N.
        (loss / n_batches).backward()
        used += 1

    eranks: dict[str, float] = {}
    sens: dict[str, float] = {}
    spectra: dict[str, list[float]] = {}
    for t, w in zip(targets, target_weights):
        g = w.grad
        if g is None:
            raise RuntimeError(f"No gradient reached {t.name}; the probe cannot score it.")
        g32 = g.detach().float()
        s = torch.linalg.svdvals(g32)
        eranks[t.name] = effective_rank(s)
        sens[t.name] = float((w.detach().float() * g32).abs().mean())
        spectra[t.name] = s[:keep_spectrum].cpu().tolist()

    _zero_grads(target_weights)
    for n, p in model.named_parameters():
        p.requires_grad_(original_flags[n])

    scores = _combine(signal, targets, eranks, sens)
    return ProbeResult(
        scores=scores,
        eranks=eranks,
        sensitivities=sens,
        spectra=spectra,
        n_batches=used,
        seconds=time.time() - start,
    )


def heuristic_scores(targets: list[TargetModule], signal: str) -> dict[str, float]:
    """Scores available without measuring anything.

    ``depth`` is the control for the strongest pattern the probe produces: measured
    effective rank decays with depth, so a linear decay in layer index reproduces the
    shape of the allocation for free. Any benefit AR-LoRA claims over this baseline is
    benefit attributable to measurement rather than to the depth prior.
    """
    if signal == "uniform":
        return {t.name: 1.0 for t in targets}
    if signal == "depth":
        n_layers = max(t.layer for t in targets) + 1
        return {t.name: float(n_layers - t.layer) for t in targets}
    raise ValueError(f"{signal!r} is not gradient-free; run the probe instead.")


def _combine(
    signal: str,
    targets: list[TargetModule],
    eranks: dict[str, float],
    sens: dict[str, float],
) -> dict[str, float]:
    if signal not in SIGNALS:
        raise ValueError(f"Unknown probe signal {signal!r}; expected one of {SIGNALS}.")
    if signal == "erank":
        return dict(eranks)
    if signal == "sensitivity":
        return dict(sens)
    if signal == "nuclear":
        # Reported as ineffective by GoRA; retained as an ablation control.
        return {t.name: eranks[t.name] * sens[t.name] * t.cost for t in targets}
    if signal == "erank_x_sens":
        return {t.name: eranks[t.name] * sens[t.name] for t in targets}
    return heuristic_scores(targets, signal)


def _is_head(name: str) -> bool:
    return any(k in name for k in ("classifier", "pooler", "score"))


def _warmup_head(
    model: nn.Module,
    loader: DataLoader,
    head_params: list[torch.Tensor],
    device: torch.device,
    steps: int,
    lr: float,
) -> None:
    frozen = {n: p.requires_grad for n, p in model.named_parameters()}
    for n, p in model.named_parameters():
        p.requires_grad_(_is_head(n))
    opt = torch.optim.AdamW(head_params, lr=lr)
    model.train()
    done = 0
    while done < steps:
        for batch in loader:
            if done >= steps:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            done += 1
    for n, p in model.named_parameters():
        p.requires_grad_(frozen[n])
