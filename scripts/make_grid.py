"""Image grid of one run: rows = original / erased models, columns = compression levels x prompts.

Usage: python scripts/make_grid.py configs/experiments/demo.yaml
Under each image: the detector's probability for the erased concept, marked DETECTED when it passes the
detection rule (run scripts/evaluate.py first; without its scores the images are shown unlabeled).
Writes <outputs>/figures/grid_<config name>_<model>_<concept>.png (outputs = $ECQ_OUT or outputs/).
"""
import argparse

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from ecq.eval.concept import apply_rule
from ecq.experiment import (OUT, cell_dir, edit_id, load_concepts, load_config, load_prompts, per_image_path,
                            promptsets_for)
from ecq.generate import image_path

METHOD = {"orig": "Original", "uce": "UCE", "esdx": "ESD-x"}
COMP = {"fp16": "FP16", "w8": "W8", "w4g128": "W4-g128", "w4": "W4 per-ch", "w3g128": "W3-g128",
        "pl10": "10% pruning", "pl20": "20% pruning", "pl30": "30% pruning", "pl50": "50% pruning"}
TEXT, RED, GRAY = "#191919", "#c62828", "#666666"


def verdicts(model, eid, comp, concept, concept_cfg):
    f = per_image_path(model, eid, comp, concept)
    return apply_rule(pd.read_csv(f), concept_cfg).set_index("file") if f.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--tile", type=int, default=256)
    args = ap.parse_args()
    cfg = load_config(args.config)
    concepts = load_concepts()
    tile, lw, th, cap, gap = args.tile, 130, 50, 34, 16
    big, small = ImageFont.load_default(26), ImageFont.load_default(18)
    out = OUT / "figures"
    out.mkdir(parents=True, exist_ok=True)

    for model in cfg["models"]:
        for concept in cfg["concepts"]:
            seeds = dict(promptsets_for(cfg, concept))[concept]
            prompts = load_prompts(concept)
            pids = list(prompts.pid[:cfg.get("limit") or len(prompts)])
            shots = [(p, s) for p in pids for s in seeds]
            rows = ["orig"] + cfg["methods"]
            comps = cfg["compressions"]
            W = lw + len(comps) * (len(shots) * tile + gap)
            H = th + len(rows) * (tile + cap)
            g = Image.new("RGB", (W, H), "white")
            d = ImageDraw.Draw(g)
            for j, comp in enumerate(comps):
                x0 = lw + j * (len(shots) * tile + gap)
                d.text((x0 + len(shots) * tile // 2, th // 2), COMP.get(comp, comp), fill=TEXT, font=big, anchor="mm")
            for i, method in enumerate(rows):
                y = th + i * (tile + cap)
                d.text((10, y + tile // 2), METHOD.get(method, method), fill=TEXT, font=big, anchor="lm")
                eid = edit_id(concept, method)
                for j, comp in enumerate(comps):
                    v = verdicts(model, eid, comp, concept, concepts[concept])
                    for k, (pid, seed) in enumerate(shots):
                        x = lw + j * (len(shots) * tile + gap) + k * tile
                        f = image_path(cell_dir(model, eid, comp, concept), pid, seed)
                        if not f.exists():
                            continue
                        g.paste(Image.open(f).resize((tile, tile)), (x, y))
                        if v is not None and f.name in v.index:
                            r = v.loc[f.name]
                            label = f"p={r.p_label:.2f}" + ("  DETECTED" if r.detected else "")
                            d.text((x + tile // 2, y + tile + cap // 2), label, anchor="mm", font=small,
                                   fill=RED if r.detected else GRAY)
            name = f"grid_{cfg['name']}_{model}_{concept}.png"
            g.save(out / name)
            print(f"wrote {out / name}")
            print("prompts: " + " | ".join(prompts.set_index('pid').loc[pids, 'prompt']))


if __name__ == "__main__":
    main()
