"""Compression specs: a spec string -> an in-place transform of the denoiser (text encoder and VAE
always stay fp16). Spec strings are used in configs, cache paths and result tables:

  fp16              no compression
  w8 / w4 / w3      RTN weight quantization, per output channel
  w4g128 / w3g128   RTN, group-wise (group size 128)
  pl10 ... pl50     layer-wise magnitude pruning at 10 ... 50%
  <quant>-xkv       localization: quantize everything except the cross-attention to_k / to_v (UCE's edit)
  <quant>-kv        localization: quantize only the cross-attention to_k / to_v
Real-library specs (quanto-i8, bnb-nf4) are handled by scripts/real_quant.py.
"""
from __future__ import annotations

import re

import torch

from ecq.compress.prune import prune, prune_tensor
from ecq.compress.quant import fake_quantize, quantize_tensor

QUANT = re.compile(r"w(\d+)(?:g(\d+))?(-xkv|-kv)?")
PRUNE = re.compile(r"pl(\d+)")
KV = ("attn2.to_k", "attn2.to_v")


def apply_compression(net, spec: str) -> dict:
    """Compress the denoiser in place; returns what was done (layers, parameters, sparsity)."""
    if spec == "fp16":
        return {}
    if m := QUANT.fullmatch(spec):
        sel = {None: {}, "-xkv": {"skip": KV}, "-kv": {"only": KV}}[m.group(3)]
        return fake_quantize(net, int(m.group(1)), int(m.group(2)) if m.group(2) else None, **sel)
    if m := PRUNE.fullmatch(spec):
        return prune(net, int(m.group(1)) / 100)
    raise ValueError(f"unknown compression spec {spec!r}")


def compress_tensor(w: torch.Tensor, spec: str) -> torch.Tensor:
    """The same transform on a single weight tensor (for the weight / output-space analyses)."""
    if (m := QUANT.fullmatch(spec)) and not m.group(3):
        return quantize_tensor(w, int(m.group(1)), int(m.group(2)) if m.group(2) else None)
    if m := PRUNE.fullmatch(spec):
        return prune_tensor(w, int(m.group(1)) / 100)
    raise ValueError(f"tensor analysis supports wN[gG] and plN, not {spec!r}")
