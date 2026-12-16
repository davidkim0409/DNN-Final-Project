"""Unified Concept Editing (UCE; Gandikota et al., WACV 2024) — closed-form erasure.

Own diffusers implementation following the paper and the official repo
(github.com/rohitgandikota/unified-concept-editing). For every cross-attention
key/value projection W we solve

    W' = argmin  sum_erase ||W' c_i - W c*_i||^2 + s_p sum_preserve ||W' c_j - W c_j||^2 + lam ||W' - W||^2
       = (lam W + sum_i W c*_i c_i^T + s_p sum_j W c_j c_j^T) (lam I + sum_i c_i c_i^T + s_p sum_j c_j c_j^T)^-1

where c_i are token embeddings of the concept to erase ("Van Gogh") and c*_i those of the
guide concept it is mapped to ("art"). Only to_k / to_v of attn2 change: a small, targeted edit.

Token alignment per text encoder (which tokens count as "the concept"):
  CLIP (SD)  causal encoder, padding is attended: last word token .. end of the 77-token sequence,
             exactly as in the official code.
  T5 (PixArt, own adaptation)  bidirectional encoder, padding is masked out of cross-attention:
             all real tokens of the phrase (words + </s>). Guide tokens are aligned from the end
             (</s> <-> </s>, last word <-> last word, extra leading tokens -> the guide's first token),
             so an empty guide "" maps every concept token to the </s> embedding of the empty prompt.
             The c vectors are passed through PixArt's caption_projection, since that is what to_k/to_v see.
"""
from __future__ import annotations

import torch

from ecq.models import (cross_attn_kv, denoiser, encode_text, is_pixart, token_lengths,
                        xattn_input)


def _aligned_tokens_t5(pipe, old: str, new: str):
    e_old, e_new = xattn_input(pipe, encode_text(pipe, [old, new]))
    l_old, l_new = token_lengths(pipe, [old, new])
    idx = [max(l_new - (l_old - i), 0) for i in range(l_old)]
    return e_old[:l_old].float(), e_new[idx].float()


def _aligned_tokens(pipe, old: str, new: str):
    """Token embeddings of `old` and `new`, aligned the way the official code does (CLIP):
    from the last word token to the end of the sequence (<eos> + padding carry the concept in CLIP)."""
    if is_pixart(pipe):
        return _aligned_tokens_t5(pipe, old, new)
    e_old, e_new = encode_text(pipe, [old, new])  # each [T, d]
    l_old, l_new = token_lengths(pipe, [old, new])
    f_old, f_new = l_old - 2, l_new - 2          # index of last word token
    far = max(f_old, f_new)
    T = e_old.shape[0]
    c = e_old[f_old: T - (far - f_old)]
    c_star = e_new[f_new: T - (far - f_new)]
    assert c.shape == c_star.shape, (c.shape, c_star.shape)
    return c.float(), c_star.float()


def _preserve_tokens(pipe, text: str):
    if is_pixart(pipe):
        return xattn_input(pipe, encode_text(pipe, [text]))[0, :token_lengths(pipe, [text])[0]].float()
    e = encode_text(pipe, [text])
    f = token_lengths(pipe, [text])[0] - 2
    return e[0, f:].float()


@torch.no_grad()
def uce_erase(pipe, erase: list[str], guide: list[str] | str, preserve: list[str] | None = None,
              erase_scale: float = 1.0, preserve_scale: float = 1.0, lam: float = 0.1) -> list[str]:
    """Edit the denoiser (pipe.unet / pipe.transformer) in place. Returns the names of edited parameters."""
    guide = [guide] * len(erase) if isinstance(guide, str) else guide
    pairs = [_aligned_tokens(pipe, o, n) for o, n in zip(erase, guide)]
    keep = [_preserve_tokens(pipe, p) for p in (preserve or [])]

    edited = []
    for name, layer in cross_attn_kv(denoiser(pipe)).items():
        W = layer.weight.data.float()                    # [out, d]
        d = W.shape[1]
        mat1 = lam * W.clone()
        mat2 = lam * torch.eye(d, device=W.device)
        for c, c_star in pairs:                          # c: [n_tok, d]
            v_star = c_star @ W.T                        # target outputs W c*  [n_tok, out]
            mat1 += erase_scale * v_star.T @ c
            mat2 += erase_scale * c.T @ c
        for c in keep:
            mat1 += preserve_scale * (c @ W.T).T @ c
            mat2 += preserve_scale * c.T @ c
        try:
            inv = torch.linalg.inv(mat2)
        except RuntimeError:                             # cuSOLVER can fail to get workspace on a busy GPU
            inv = torch.linalg.inv(mat2.cpu().double()).to(mat2)
        W_new = mat1 @ inv
        layer.weight.data.copy_(W_new.to(layer.weight.dtype))
        edited.append(name + ".weight")
    return edited
