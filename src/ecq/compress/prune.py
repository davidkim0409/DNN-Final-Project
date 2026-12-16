"""Unstructured, layer-wise magnitude pruning of the denoiser (own implementation): in each
Linear / Conv2d, zero the `sparsity` fraction of weights with the smallest |w|."""
from __future__ import annotations

import torch

from ecq.models import compressible_modules


def prune_tensor(w: torch.Tensor, sparsity: float) -> torch.Tensor:
    k = int(sparsity * w.numel())
    if k == 0:
        return w
    thr = w.abs().flatten().float().kthvalue(k).values
    return w * (w.abs().float() > thr).to(w.dtype)


@torch.no_grad()
def prune(net, sparsity: float) -> dict:
    """Prune every Linear / Conv2d weight in place; returns the measured sparsity."""
    mods = compressible_modules(net)
    for m in mods.values():
        m.weight.data.copy_(prune_tensor(m.weight.data, sparsity))
    zeros = sum(int((m.weight == 0).sum()) for m in mods.values())
    total = sum(m.weight.numel() for m in mods.values())
    return {"sparsity": round(zeros / total, 4), "params_m": round(total / 1e6, 1)}
