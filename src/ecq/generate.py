"""Cached, deterministic image generation.

Each image is keyed by (prompt id, seed). Its initial latent depends only on that key, so
the same (prompt, seed) starts from the *same noise* in every grid cell — differences between
cells come from the weights alone, and image grids line up for side-by-side comparison.
Images that already exist on disk are skipped, so runs are resumable and evaluation never
has to regenerate.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from ecq.models import call_kwargs, denoiser, get_spec


def latent_for(pid: int, seed: int, shape) -> torch.Tensor:
    g = torch.Generator("cpu").manual_seed(1_000_003 * seed + pid)
    return torch.randn(shape, generator=g)


def image_path(cell_dir: Path, pid: int, seed: int) -> Path:
    return cell_dir / f"{pid:04d}_s{seed}.png"


@torch.no_grad()
def generate_cell(pipe, model_key: str, prompts: list[tuple[int, str]], seeds: list[int], cell_dir,
                  batch_size: int = 8, meta: dict | None = None) -> dict:
    """Generate every (prompt, seed) image missing from cell_dir. Returns timing stats."""
    spec = get_spec(model_key)
    cell_dir = Path(cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(pid, p, s) for pid, p in prompts for s in seeds if not image_path(cell_dir, pid, s).exists()]
    net = denoiser(pipe)
    shape = (net.config.in_channels, spec.resolution // 8, spec.resolution // 8)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for i in range(0, len(jobs), batch_size):
        chunk = jobs[i:i + batch_size]
        latents = torch.stack([latent_for(pid, s, shape) for pid, _, s in chunk]).to(pipe.device, net.dtype)
        images = pipe([p for _, p, _ in chunk], latents=latents, num_inference_steps=spec.steps,
                      guidance_scale=spec.guidance, height=spec.resolution, width=spec.resolution,
                      **call_kwargs(pipe)).images
        for (pid, _, s), im in zip(chunk, images):
            im.save(image_path(cell_dir, pid, s))
    dt = time.time() - t0
    stats = {"generated": len(jobs), "sec": round(dt, 1),
             "sec_per_img": round(dt / len(jobs), 3) if jobs else None,
             "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    with open(cell_dir / "meta.jsonl", "a") as f:
        f.write(json.dumps({**(meta or {}), **stats, "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    return stats
