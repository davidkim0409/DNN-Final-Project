"""Model registry and loading helpers.

Adding a model = adding a registry entry. Two code paths ("kind"):
  sd     SD 1.x         U-Net denoiser, CLIP text encoder (77 tokens, causal, padding attended)
  pixart PixArt-alpha   diffusion transformer (DiT), T5-XXL text encoder (120 tokens, padding masked),
                        text goes through `caption_projection` before cross-attention
Everything downstream works on `denoiser(pipe)` (pipe.unet or pipe.transformer) and the helpers
`text_cond` / `denoise`, so erasure, compression and generation share one code path.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from diffusers import (DPMSolverMultistepScheduler, PixArtAlphaPipeline, PixArtTransformer2DModel,
                       StableDiffusionPipeline, UNet2DConditionModel)
from safetensors.torch import load_file, save_file


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    kind: str          # "sd" or "pixart"
    resolution: int
    steps: int = 25
    guidance: float = 7.5


REGISTRY: dict[str, ModelSpec] = {
    "sd14": ModelSpec("sd14", "CompVis/stable-diffusion-v1-4", "sd", 512),
    # Second model family: DiT + T5. Its own recommended sampling settings (20 steps, CFG 4.5).
    "pixart": ModelSpec("pixart", "PixArt-alpha/PixArt-XL-2-512x512", "pixart", 512, steps=20, guidance=4.5),
}

T5_MAX_LEN = 120   # PixArt-alpha's prompt length


def get_spec(key: str) -> ModelSpec:
    return REGISTRY[key]


def load_pipeline(key: str, device: str = "cuda", dtype=torch.float16):
    spec = get_spec(key)
    kwargs = dict(torch_dtype=dtype, variant="fp16", use_safetensors=True)
    if spec.kind == "pixart":
        cls = PixArtAlphaPipeline
        # the repo has fp16 text encoder / VAE files but only an fp32 transformer
        kwargs["transformer"] = load_denoiser(key, dtype)
    else:
        cls = StableDiffusionPipeline
        # Concepts studied are benign (art style / objects); the NSFW checker would only add noise.
        kwargs.update(safety_checker=None, requires_safety_checker=False)
    pipe = cls.from_pretrained(spec.repo, **kwargs)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def load_denoiser(key: str, dtype=torch.float16):
    """The denoiser alone (U-Net or transformer), e.g. for CPU weight analysis."""
    spec = get_spec(key)
    if spec.kind == "pixart":
        return PixArtTransformer2DModel.from_pretrained(spec.repo, subfolder="transformer", torch_dtype=dtype)
    return UNet2DConditionModel.from_pretrained(spec.repo, subfolder="unet", variant="fp16", torch_dtype=dtype)


def denoiser(pipe):
    """The network that is erased and compressed: pipe.unet (SD) or pipe.transformer (PixArt)."""
    return pipe.transformer if getattr(pipe, "transformer", None) is not None else pipe.unet


def is_pixart(pipe) -> bool:
    return isinstance(pipe, PixArtAlphaPipeline)


def call_kwargs(pipe) -> dict:
    """Extra pipeline-call arguments per model family."""
    return {"clean_caption": False} if is_pixart(pipe) else {}


# ---------------------------------------------------------------- prompt encoding
@torch.no_grad()
def encode_text(pipe, prompts: list[str]) -> torch.Tensor:
    """Per-token text-encoder outputs, shape [B, T, D] (T = 77 for CLIP, 120 for T5)."""
    if is_pixart(pipe):
        embeds, _, _, _ = pipe.encode_prompt(prompts, do_classifier_free_guidance=False, device=pipe.device,
                                             clean_caption=False, max_sequence_length=T5_MAX_LEN)
    else:
        embeds, _ = pipe.encode_prompt(prompts, pipe.device, 1, False)
    return embeds


def token_lengths(pipe, prompts: list[str]) -> list[int]:
    """Number of real tokens: <sos> + words + <eos> for CLIP; words + </s> for T5."""
    max_len = T5_MAX_LEN if is_pixart(pipe) else pipe.tokenizer.model_max_length
    tok = pipe.tokenizer(prompts, padding="max_length", max_length=max_len, truncation=True, return_tensors="pt")
    return tok.attention_mask.sum(dim=1).tolist()


@torch.no_grad()
def text_cond(pipe, prompts: list[str]) -> dict:
    """Conditioning kwargs for one denoiser forward pass on a batch of prompts."""
    if is_pixart(pipe):
        embeds, mask, _, _ = pipe.encode_prompt(prompts, do_classifier_free_guidance=False, device=pipe.device,
                                                clean_caption=False, max_sequence_length=T5_MAX_LEN)
        return {"encoder_hidden_states": embeds, "encoder_attention_mask": mask,
                "added_cond_kwargs": {"resolution": None, "aspect_ratio": None}}
    return {"encoder_hidden_states": encode_text(pipe, prompts)}


def denoise(net, z: torch.Tensor, t, cond: dict) -> torch.Tensor:
    """Noise prediction eps(z, t, c) for either denoiser type."""
    if isinstance(net, PixArtTransformer2DModel):
        ts = torch.as_tensor(t, device=z.device).reshape(-1).expand(z.shape[0])
        out = net(z, timestep=ts, **cond).sample
        return out.chunk(2, dim=1)[0] if out.shape[1] == 2 * z.shape[1] else out   # drop learned sigma
    return net(z, t, **cond).sample


@torch.no_grad()
def xattn_input(pipe, embeds: torch.Tensor) -> torch.Tensor:
    """What the cross-attention to_k / to_v actually see: the text embeddings for SD,
    caption_projection(T5 embeddings) for PixArt."""
    net = denoiser(pipe)
    proj = getattr(net, "caption_projection", None)
    return proj(embeds.to(net.dtype)) if proj is not None else embeds


# ---------------------------------------------------------------- module selection
def cross_attn_kv(unet) -> dict[str, torch.nn.Linear]:
    """Key/value projections of every cross-attention layer (what UCE edits)."""
    return {n: m for n, m in unet.named_modules()
            if n.endswith("attn2.to_k") or n.endswith("attn2.to_v")}


def esd_x_param_names(unet) -> list[str]:
    """Parameters trained by ESD-x: every cross-attention (attn2) parameter, as in the official repo."""
    return [n for n, _ in unet.named_parameters() if "attn2" in n]


def compressible_modules(unet) -> dict[str, torch.nn.Module]:
    """All Linear and Conv2d layers of the denoiser (targets of quantization/pruning).
    Text encoder and VAE are never compressed, for every model."""
    return {n: m for n, m in unet.named_modules() if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))}


# ---------------------------------------------------------------- edits on disk
def save_edit(unet, names: list[str], path, meta: dict | None = None):
    sd = {n: p.detach().to(torch.float16).contiguous().cpu() for n, p in unet.named_parameters() if n in set(names)}
    save_file(sd, str(path), metadata={k: str(v) for k, v in (meta or {}).items()})


def apply_edit(unet, path):
    sd = load_file(str(path))
    missing = set(sd) - {n for n, _ in unet.named_parameters()}
    if missing:
        raise KeyError(f"edit has unknown params: {sorted(missing)[:3]}")
    unet.load_state_dict(sd, strict=False)
    return list(sd)


def snapshot_params(unet, names=None) -> dict[str, torch.Tensor]:
    """CPU copy of (selected) parameters, used to restore weights between grid cells."""
    sel = None if names is None else set(names)
    return {n: p.detach().clone().cpu() for n, p in unet.named_parameters() if sel is None or n in sel}


def restore_params(unet, snap: dict[str, torch.Tensor]):
    unet.load_state_dict(snap, strict=False)
