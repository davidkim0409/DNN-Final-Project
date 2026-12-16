"""Weight-only post-training quantization of the denoiser (own implementation).

Simulated ("fake") quantization: weights are rounded to a b-bit asymmetric min-max grid
(round-to-nearest, RTN, the baseline used in the LLM-unlearning paper) and stored back
de-quantized in fp16. Numerically identical to a real int-b kernel's output, works for
*every* Linear and Conv2d (real libraries such as bitsandbytes / quanto only handle Linear),
and supports any bit-width and per-channel or group-wise scales.
"""
from __future__ import annotations

import torch

from ecq.models import compressible_modules


def _groups(w: torch.Tensor, group_size: int | None) -> tuple[torch.Tensor, int]:
    """Weights as [out, n_groups, group], zero-padded to whole groups. No group size = one group per
    output channel (per-channel scales). Returns (groups, padding)."""
    x = w.detach().float().reshape(w.shape[0], -1)                   # [out, in*kh*kw]
    g = group_size or x.shape[1]
    pad = (-x.shape[1]) % g
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    return x.reshape(w.shape[0], -1, g), pad


def _rtn(x: torch.Tensor, bits: int):
    """Integer codes, scale and zero point of an asymmetric min-max grid per group (last dim)."""
    qmax = 2 ** bits - 1
    lo, hi = x.amin(dim=-1, keepdim=True), x.amax(dim=-1, keepdim=True)
    scale = ((hi - lo) / qmax).clamp(min=1e-12)
    zero = torch.round(-lo / scale)
    return torch.clamp(torch.round(x / scale) + zero, 0, qmax), scale, zero


def quantize_tensor(w: torch.Tensor, bits: int, group_size: int | None = None) -> torch.Tensor:
    """RTN quantize -> dequantize, scales per output channel or per group of `group_size` input weights."""
    x, pad = _groups(w, group_size)
    q, scale, zero = _rtn(x, bits)
    x_hat = ((q - zero) * scale).reshape(w.shape[0], -1)
    if pad:
        x_hat = x_hat[:, :-pad]
    return x_hat.reshape(w.shape).to(w.dtype)


def quantize_codes(w: torch.Tensor, bits: int, group_size: int | None = None) -> torch.Tensor:
    """Integer codes (for analysis: did an edit survive rounding?)."""
    q = _rtn(_groups(w, group_size)[0], bits)[0].to(torch.int16)
    return q if group_size else q.reshape(w.shape[0], -1)


def quant_step(w: torch.Tensor, bits: int, group_size: int | None = None) -> torch.Tensor:
    """Mean quantization step (grid spacing) over channels / groups."""
    x = _groups(w, group_size)[0]
    return ((x.amax(-1) - x.amin(-1)) / (2 ** bits - 1)).mean()


@torch.no_grad()
def fake_quantize(net, bits: int, group_size: int | None = None, skip: tuple[str, ...] = (),
                  only: tuple[str, ...] = ()) -> dict:
    """Quantize all Linear/Conv2d weights of the denoiser in place. Biases / norms stay fp16.
    skip: leave modules whose name contains any of these; only: quantize just those modules."""
    n_layers, n_params = 0, 0
    for name, m in compressible_modules(net).items():
        if any(s in name for s in skip) or (only and not any(s in name for s in only)):
            continue
        m.weight.data.copy_(quantize_tensor(m.weight.data, bits, group_size))
        n_layers += 1
        n_params += m.weight.numel()
    return {"layers": n_layers, "params_m": round(n_params / 1e6, 1)}
