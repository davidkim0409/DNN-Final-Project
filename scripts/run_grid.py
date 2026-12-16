"""Run an experiment grid: create missing edits, then generate every missing image.

Usage: python scripts/run_grid.py configs/experiments/sd14.yaml [--only-edits] [--comps fp16,w8] [--limit 2]
A config may also set `limit` (first N prompts per set), as configs/experiments/demo.yaml does.
Resumable: existing edits and images are skipped. Log: outputs/logs/grid_<name>.log
"""
import argparse
import time

import torch

from ecq.compress import apply_compression
from ecq.experiment import OUT, cell_dir, edit_id, edit_path, ensure_edit, load_config, load_prompts, promptsets_for
from ecq.generate import generate_cell, image_path
from ecq.models import apply_edit, denoiser, load_pipeline, restore_params, snapshot_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--only-edits", action="store_true")
    ap.add_argument("--comps", default=None, help="comma list overriding the config's compressions")
    ap.add_argument("--methods", default=None, help="comma list overriding the config's methods")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N prompts per set only")
    args = ap.parse_args()
    cfg = load_config(args.config)
    comps = args.comps.split(",") if args.comps else cfg["compressions"]
    limit = args.limit or cfg.get("limit")
    if args.methods:
        cfg["methods"] = args.methods.split(",")
    logf = OUT / "logs" / f"grid_{cfg['name']}.log"
    logf.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")

    for model in cfg["models"]:
        pipe = load_pipeline(model)
        orig = snapshot_params(denoiser(pipe))
        log(f"== model {model}")

        # 1) edits
        for concept in cfg["concepts"]:
            for method in cfg["methods"]:
                if not edit_path(model, concept, method).exists():
                    log(f"creating edit {model}/{concept}/{method}")
                    ensure_edit(pipe, model, concept, method, log=log)
                    restore_params(denoiser(pipe), orig)
        if args.only_edits:
            continue

        # 2) generation, compression-major
        edits = [(None, "orig")] + [(c, m) for c in cfg["concepts"] for m in cfg["methods"]]
        for comp in comps:
            for concept, method in edits:
                eid = edit_id(concept, method)
                todo = []
                for ps, seeds in promptsets_for(cfg, concept):
                    prompts = load_prompts(ps)
                    if limit:
                        prompts = prompts.head(limit)
                    d = cell_dir(model, eid, comp, ps)
                    if any(not image_path(d, pid, s).exists() for pid in prompts.pid for s in seeds):
                        todo.append((ps, seeds, prompts, d))
                if not todo:
                    continue
                restore_params(denoiser(pipe), orig)
                if method != "orig":
                    apply_edit(denoiser(pipe), edit_path(model, concept, method))
                info = apply_compression(denoiser(pipe), comp)
                for ps, seeds, prompts, d in todo:
                    st = generate_cell(pipe, model, list(zip(prompts.pid, prompts.prompt)), seeds, d,
                                       batch_size=cfg["batch_size"],
                                       meta={"model": model, "edit": eid, "comp": comp, "promptset": ps, **info})
                    log(f"{model} {eid:20s} {comp:7s} {ps:20s} {st}")
        restore_params(denoiser(pipe), orig)
        del pipe
        torch.cuda.empty_cache()
    log("grid done")


if __name__ == "__main__":
    main()
