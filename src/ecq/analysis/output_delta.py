"""Does an erasure edit survive compression *where it matters*: on the text tokens the edited
cross-attention key/value projections actually see?

The weight-space view (weight_delta.py) treats every direction of dW alike. But to_k / to_v only ever
multiply text embeddings, so what counts is dW C, with C the token embeddings of real prompts.
For an edited tensor (W, W' = W + dW), compression Q and a token matrix C [n_tok, d]:

  edit_out   = ||dW C|| / ||W C||                         how much the edit moves the keys/values
  kept       = <(Q(W')-Q(W)) C, dW C> / ||dW C||^2        share of the edit's effect still present
                                                          (1 = intact, 0 = undone, can exceed 1)
  out_cos    = cos((Q(W')-Q(W)) C, dW C)                  does the surviving change point the same way
  noise_edit = ||(Q(W)-W) C|| / ||dW C||                  compression error vs edit, both on C

C for the concept prompt set: the prompts the recovery metric is computed on. For the neighbor set
the edit should be small (edit_out), as a control.
"""
from __future__ import annotations

import torch

from ecq.compress import compress_tensor


@torch.no_grad()
def output_survival(w0: torch.Tensor, w1: torch.Tensor, C: torch.Tensor, spec: str) -> dict:
    w0, w1, C = w0.float(), w1.float(), C.float()
    d = w1 - w0
    dC = C @ d.T                                     # [n_tok, out]
    dn = dC.norm()
    if dn == 0:
        return {}
    q0, q1 = compress_tensor(w0, spec), compress_tensor(w1, spec)
    sC = C @ (q1 - q0).T
    return {"edit_out": float(dn / (C @ w0.T).norm()),
            "kept": float((sC * dC).sum() / dn ** 2),
            "out_cos": float((sC * dC).sum() / (sC.norm() * dn + 1e-12)),
            "noise_edit": float((C @ (q0 - w0).T).norm() / dn),
            "_w": float(dn)}
