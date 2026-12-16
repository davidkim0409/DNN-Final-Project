"""Environment check: GPU/driver/CUDA, library versions, disk, and Hugging Face model access.

Usage: python scripts/env_check.py
Writes outputs/logs/env.json.
"""
import importlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBS = ["torch", "torchvision", "diffusers", "transformers", "accelerate", "safetensors", "bitsandbytes",
        "optimum.quanto", "cleanfid", "pandas", "yaml", "PIL", "huggingface_hub", "ecq"]


def main():
    info = {"python": sys.version.split()[0], "platform": platform.platform()}

    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        info["nvidia_smi"] = smi.stdout.strip()
    except Exception as e:  # noqa: BLE001
        info["nvidia_smi"] = f"FAIL: {e}"

    libs = {}
    for name in LIBS:
        try:
            mod = importlib.import_module(name)
            libs[name] = getattr(mod, "__version__", "ok")
        except Exception as e:  # noqa: BLE001
            libs[name] = f"FAIL: {type(e).__name__}: {str(e)[:150]}"
    info["libs"] = libs

    import torch
    info["torch_cuda"] = torch.version.cuda
    info["cudnn"] = torch.backends.cudnn.version()
    info["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = {"name": p.name, "vram_gb": round(p.total_memory / 2**30, 1),
                       "capability": f"{p.major}.{p.minor}"}
        x = torch.randn(512, 512, device="cuda", dtype=torch.float16)
        info["gpu_matmul_ok"] = bool(torch.isfinite(x @ x).all())

    du = shutil.disk_usage(ROOT)
    info["disk_free_gb"] = round(du.free / 2**30, 1)

    from huggingface_hub import HfApi

    from ecq.eval.concept import CLIP_ID
    from ecq.models import REGISTRY
    api = HfApi()
    access = {}
    for key, repo in {**{k: s.repo for k, s in REGISTRY.items()}, "clip": CLIP_ID}.items():
        try:
            m = api.model_info(repo)
            access[key] = {"repo": repo, "ok": True, "gated": getattr(m, "gated", None)}
        except Exception as e:  # noqa: BLE001
            access[key] = {"repo": repo, "ok": False, "error": f"{type(e).__name__}: {str(e)[:150]}"}
    info["hf_models"] = access

    out = ROOT / "outputs" / "logs" / "env.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
