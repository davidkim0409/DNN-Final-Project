"""Does an erasure edit survive compression? A weight-space view of the recovery mechanism.

For each edited tensor (original W, edited W' = W + dW) and compression C we measure
  rel_edit    = ||dW|| / ||W||                          size of the edit
  retention   = ||C(W') - C(W)|| / ||dW||               share of the edit that is still there after compression
  cos         = cos(C(W') - C(W), dW)                   whether what is left still points the same way
  frac_code   = share of weights whose quantized code changes because of the edit (quantization only)
In the LLM-unlearning paper's account, recovery happens when the edit is smaller than the
quantization step, so C(W') ≈ C(W): low retention / frac_code.
"""
from __future__ import annotations

import torch

from ecq.compress import QUANT, compress_tensor
from ecq.compress.quant import quant_step, quantize_codes


@torch.no_grad()
def edit_survival(w0: torch.Tensor, w1: torch.Tensor, spec: str) -> dict:
    w0, w1 = w0.float(), w1.float()
    d = w1 - w0
    dn = d.norm()
    if dn == 0:
        return {}
    dc = compress_tensor(w1, spec) - compress_tensor(w0, spec)
    out = {"rel_edit": float(dn / w0.norm()), "retention": float(dc.norm() / dn),
           "cos": float((dc * d).sum() / (dc.norm() * dn + 1e-12))}
    if m := QUANT.fullmatch(spec):
        b, g = int(m.group(1)), int(m.group(2)) if m.group(2) else None
        out["frac_code_changed"] = float((quantize_codes(w1, b, g) != quantize_codes(w0, b, g)).float().mean())
        out["edit_over_step"] = float(d.abs().mean() / quant_step(w0, b, g))   # mean |dW| vs the grid spacing
    return out
