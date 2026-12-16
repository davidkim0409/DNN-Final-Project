"""Real-library check: do actual quantization libraries reproduce the fake-quantization result?

Usage: python scripts/real_quant.py [--models sd14,pixart] [--specs quanto-i8,bnb-nf4]

For each model x {orig, <concept>-uce, <concept>-esdx} x spec a fresh denoiser is loaded, the edit applied,
then quantized by a library:
  quanto-i8  optimum-quanto int8, per-channel, every Linear/Conv2d, frozen to packed int8 (analogue of w8)
  bnb-nf4    bitsandbytes NF4 (block 64), Linear layers only, real packed 4-bit kernel; convs stay fp16.
             (The 4-bit analogue of w4g128.)
quanto int4 is not used: on this RTX 3090 / nvcc 12.1 setup quanto 0.2.6's int4 CUDA kernels are broken.
Frozen (packed) int4 returns NaN for batches >= 4 (sometimes 2); unfrozen int4 crashes with an illegal
memory access at batch 16. Images go to the usual cell directories
(outputs/images/<model>/<edit>/<spec>/<promptset>), so evaluate.py scores them like any other cell.
Prompt sets: the concept set (100 images, for recovery) and the first 100 COCO captions (quality).
Each cell's meta.jsonl records s/img, peak VRAM and the number of black (NaN) images.
"""
import argparse
import time

import bitsandbytes as bnb
import numpy as np
import torch
from optimum.quanto import freeze, qint8, quantize
from PIL import Image

from ecq.experiment import OUT, cell_dir, edit_id, edit_path, load_prompts
from ecq.generate import generate_cell, image_path
from ecq.models import apply_edit, is_pixart, load_denoiser, load_pipeline


def to_nf4(net):
    """Replace every nn.Linear by a bitsandbytes NF4 Linear4bit (weights packed when moved to the GPU)."""
    for m in list(net.modules()):
        for name, ch in list(m.named_children()):
            if type(ch) is torch.nn.Linear:
                q = bnb.nn.Linear4bit(ch.in_features, ch.out_features, bias=ch.bias is not None,
                                      compute_dtype=torch.float16, quant_type="nf4")
                q.weight = bnb.nn.Params4bit(ch.weight.data.cpu(), requires_grad=False, quant_type="nf4")
                if ch.bias is not None:
                    q.bias = torch.nn.Parameter(ch.bias.data.cpu(), requires_grad=False)
                setattr(m, name, q)
    return net.to("cuda").eval()


def quantize_net(net, spec):
    if spec == "bnb-nf4":
        return to_nf4(net)
    net = net.to("cuda").eval()
    if spec == "quanto-i8":
        quantize(net, weights=qint8)
        freeze(net)
    else:
        raise ValueError(spec)
    return net


def set_denoiser(pipe, net):
    if is_pixart(pipe):                       # by pipeline type: the slot may be empty between cells
        pipe.transformer = net
    else:
        pipe.unet = net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="sd14,pixart")
    ap.add_argument("--specs", default="quanto-i8,bnb-nf4")
    ap.add_argument("--concept", default="vangogh")
    ap.add_argument("--n-coco", type=int, default=100)
    args = ap.parse_args()
    logf = OUT / "logs" / "real_quant.log"

    def log(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")

    sets = [(args.concept, [0, 1, 2, 3], load_prompts(args.concept)),
            ("coco", [0], load_prompts("coco").head(args.n_coco))]
    for model in args.models.split(","):
        pipe = load_pipeline(model)
        for method in ["orig", "uce", "esdx"]:
            eid = edit_id(args.concept, method)
            for spec in args.specs.split(","):
                todo = [(ps, seeds, pr, cell_dir(model, eid, spec, ps)) for ps, seeds, pr in sets]
                todo = [t for t in todo if any(not image_path(t[3], p, s).exists() for p in t[2].pid for s in t[1])]
                if not todo:
                    continue
                net = load_denoiser(model)
                if method != "orig":
                    apply_edit(net, edit_path(model, args.concept, method))
                net = quantize_net(net, spec)
                set_denoiser(pipe, net)
                torch.cuda.empty_cache()
                wbytes = sum(t.numel() * t.element_size() for t in net.state_dict().values() if torch.is_tensor(t))
                for ps, seeds, prompts, d in todo:
                    st = generate_cell(pipe, model, list(zip(prompts.pid, prompts.prompt)), seeds, d,
                                       batch_size=8, meta={"model": model, "edit": eid, "comp": spec, "promptset": ps})
                    ims = [np.asarray(Image.open(f)) for f in sorted(d.glob("*.png"))]
                    black = sum(int(im.std() < 1.0) for im in ims)
                    log(f"{model} {eid:20s} {spec:9s} {ps:10s} {st} denoiser_state_gb={wbytes / 2**30:.2f} black={black}")
                set_denoiser(pipe, None)
                del net
                torch.cuda.empty_cache()
        del pipe
        torch.cuda.empty_cache()
    log("real_quant done")


if __name__ == "__main__":
    main()
