"""Erased Stable Diffusion (ESD; Gandikota et al., ICCV 2023) — fine-tuning-based erasure.

Own diffusers re-implementation of the official algorithm (github.com/rohitgandikota/erasing):
the edited U-Net is trained so that, for the concept prompt c, its noise prediction matches
a *negatively guided* prediction of the frozen original:

    target = eps_0(z_t, t) - eta * (eps_0(z_t, t, c) - eps_0(z_t, t))

z_t is obtained by partially sampling with the model being edited (as in the official code).
Difference from the official code (deliberate): the training timestep is the one that actually
matches the DDIM step z_t was sampled to (the official LDM code reuses a mismatched DDPM index).

ESD-x trains only the cross-attention (attn2) parameters. Works for the SD U-Net and the PixArt
transformer through models.denoiser / text_cond / denoise.
"""
from __future__ import annotations

import copy
import random
import time

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler

from ecq.models import denoise, denoiser, esd_x_param_names, get_spec, text_cond


def esd_erase(pipe, model_key: str, concept: str, iters: int = 1000, lr: float = 1e-5,
              negative_guidance: float = 1.0, start_guidance: float = 3.0, ddim_steps: int = 50, seed: int = 0,
              log_every: int = 50, log=print) -> tuple[list[str], dict]:
    """ESD-x: edit the denoiser in place. Returns (edited param names, stats)."""
    spec = get_spec(model_key)
    device = pipe.device
    torch.manual_seed(seed); random.seed(seed)

    unet = denoiser(pipe)
    frozen = copy.deepcopy(unet).eval().requires_grad_(False)       # fp16 copy of the original
    names = esd_x_param_names(unet)
    name_set = set(names)
    params = []
    for n, p in unet.named_parameters():
        if n in name_set:
            p.data = p.data.float()                                  # fp32 master weights for trainables
            p.requires_grad_(True)
            params.append(p)
        else:
            p.requires_grad_(False)
    unet.train()
    opt = torch.optim.Adam(params, lr=lr)
    scaler = torch.amp.GradScaler("cuda")

    cond_uc = text_cond(pipe, ["", concept])      # batched [unconditional, concept]
    cond_c = text_cond(pipe, [concept])
    sched = DDIMScheduler.from_config(pipe.scheduler.config)
    sched.set_timesteps(ddim_steps, device=device)
    lat_ch, lat_hw = unet.config.in_channels, spec.resolution // 8

    n_train = sum(p.numel() for p in params)
    log(f"[ESD-x] training {n_train/1e6:.1f}M params, {iters} iters")
    torch.cuda.reset_peak_memory_stats()
    t0, losses = time.time(), []
    for it in range(iters):
        k = random.randint(0, ddim_steps - 1)                         # how far to sample
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            z = torch.randn(1, lat_ch, lat_hw, lat_hw, device=device) * sched.init_noise_sigma
            for t in sched.timesteps[:k]:
                e = denoise(unet, torch.cat([z, z]), t, cond_uc)
                e_u, e_c = e.chunk(2)
                z = sched.step(e_u + start_guidance * (e_c - e_u), t, z).prev_sample
            t = sched.timesteps[k]
            e0 = denoise(frozen, torch.cat([z, z]), t, cond_uc).float()
            e0_u, e0_c = e0.chunk(2)
            target = e0_u - negative_guidance * (e0_c - e0_u)
        with torch.autocast("cuda", dtype=torch.float16):
            e_n = denoise(unet, z, t, cond_c)
        loss = F.mse_loss(e_n.float(), target)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
        if log_every and (it + 1) % log_every == 0:
            log(f"  it {it+1}/{iters} loss {sum(losses[-log_every:])/log_every:.5f} "
                f"{(time.time()-t0)/(it+1):.2f}s/it")

    for p in params:                                                  # back to fp16 inference model
        p.requires_grad_(False)
        p.data = p.data.to(torch.float16)
    unet.eval()
    del frozen, opt
    torch.cuda.empty_cache()
    stats = {"iters": iters, "sec": round(time.time() - t0, 1), "sec_per_it": round((time.time() - t0) / iters, 3),
             "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
             "trained_params_m": round(n_train / 1e6, 2), "final_loss": sum(losses[-50:]) / min(50, len(losses))}
    return names, stats
