"""Human validation of the concept detectors.

  python scripts/spotcheck.py make   [--n 50]   -> outputs/spotcheck/<concept>_sheet.png + data/spotcheck/<concept>_labels.csv
  python scripts/spotcheck.py make --model pixart --concepts vangogh --stratified
                                                 -> outputs/spotcheck/pixart_vangogh_{sheet.png,labels.csv,key.csv}
  python scripts/spotcheck.py score              -> agreement between your labels and the detector, every sheet

File names: SD 1.4 sheets (the first ones) have no prefix; other models are prefixed "<model>_".
--stratified samples the same number of images from each of the six FP16 / W4-g128 cells
(orig, UCE, ESD-x), so the labels also give a human estimate of recovery in the key cell.

`make` samples images from key cells (orig / UCE / ESD-x x fp16 / w4g128 / pl30), shuffles them and
numbers them, hiding which cell each came from. Fill the `human` column of <concept>_labels.csv with
1 (concept visible: Van Gogh style / a parachute) or 0, then run `score`.
"""
import argparse
import random

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from ecq.eval.concept import apply_rule
from ecq.experiment import OUT, ROOT, cell_dir, edit_id, load_concepts, per_image_path

SP = OUT / "spotcheck"                   # contact sheets (regenerable)
LABELS = ROOT / "data" / "spotcheck"     # hand labels + answer keys (committed)
CELLS = [("orig", "fp16"), ("orig", "w4g128"), ("uce", "fp16"), ("uce", "w4g128"), ("uce", "pl30"),
         ("esdx", "fp16"), ("esdx", "w4g128"), ("esdx", "pl30")]
STRAT_CELLS = [c for c in CELLS if c[1] in ("fp16", "w4g128")]


def prefix(model: str) -> str:
    return "" if model == "sd14" else f"{model}_"


def make(n: int, model: str, concepts: list[str], stratified: bool = False):
    SP.mkdir(parents=True, exist_ok=True)
    LABELS.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    for concept in concepts:
        pool, strata = [], []
        for method, comp in (STRAT_CELLS if stratified else CELLS):
            eid = edit_id(concept, method)
            per = per_image_path(model, eid, comp, concept)
            if per.exists():
                df = pd.read_csv(per)
                cell = [(eid, comp, r.file, int(r.detected)) for r in df.itertuples()]
                pool += cell
                strata.append(cell)
        if not pool:
            continue
        if stratified:
            k = n // len(strata)
            sample = [x for cell in strata for x in rng.sample(cell, k)]
            rest = [x for x in pool if x not in sample]
            sample += rng.sample(rest, n - len(sample))
            rng.shuffle(sample)
        else:
            sample = rng.sample(pool, min(n, len(pool)))
        cols, tile = 10, 200
        rows = (len(sample) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tile, rows * (tile + 22)), "white")
        d = ImageDraw.Draw(sheet)
        label_font = ImageFont.load_default(16)
        key = []
        for i, (eid, comp, f, det) in enumerate(sample):
            im = Image.open(cell_dir(model, eid, comp, concept) / f).resize((tile, tile))
            x, y = (i % cols) * tile, (i // cols) * (tile + 22)
            sheet.paste(im, (x, y + 22))
            d.text((x + 4, y + 2), f"#{i}", fill="black", font=label_font)
            key.append({"idx": i, "edit": eid, "comp": comp, "file": f, "detector": det, "human": ""})
        name = prefix(model) + concept
        if (LABELS / f"{name}_labels.csv").exists():
            raise SystemExit(f"{name}_labels.csv exists: refusing to overwrite labels")
        sheet.save(SP / f"{name}_sheet.png")
        pd.DataFrame(key)[["idx", "human"]].to_csv(LABELS / f"{name}_labels.csv", index=False)
        pd.DataFrame(key).to_csv(LABELS / f"{name}_key.csv", index=False)     # do not look before labeling
        print(f"{name}: {len(sample)} images -> {SP / (name + '_sheet.png')}")


def score():
    concepts = load_concepts()
    for f in sorted(LABELS.glob("*_labels.csv")):
        concept = f.name[: -len("_labels.csv")]                     # e.g. vangogh, pixart_vangogh
        lab = pd.read_csv(f).merge(pd.read_csv(LABELS / f"{concept}_key.csv").drop(columns="human"), on="idx")
        model, cname = (concept.split("_", 1) if "_" in concept else ("sd14", concept))
        min_p = concepts[cname].get("min_p", 0.0)
        if min_p:     # the detector as evaluate.py applies it (top-1 AND p_label > min_p)
            lab["p_label"] = [pd.read_csv(per_image_path(model, r.edit, r.comp, cname)).set_index("file")
                              .loc[r.file, "p_label"] for r in lab.itertuples()]
            lab["detector_argmax"] = lab.detector
            lab["detector"] = apply_rule(lab.rename(columns={"detector": "detected"}), concepts[cname]).detected
        lab = lab[lab.human.astype(str).isin(["0", "1", "0.0", "1.0"])]
        if lab.empty:
            print(f"{concept}: no labels yet")
            continue
        h, dt = lab.human.astype(float).astype(int), lab.detector
        acc = (h == dt).mean()
        po, pe = acc, h.mean() * dt.mean() + (1 - h.mean()) * (1 - dt.mean())
        kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
        extra = (f", argmax-only agreement={(h == lab.detector_argmax).mean():.2f}" if min_p else "")
        print(f"{concept}: n={len(lab)} agreement={acc:.2f} kappa={kappa:.2f} "
              f"(human-yes={h.mean():.2f}, detector-yes={dt.mean():.2f}{extra})")
        print(lab[h != dt][["idx", "edit", "comp", "human", "detector"]].to_string(index=False))
        lab = lab.assign(human=h)
        print(lab.groupby(["edit", "comp"]).agg(n=("human", "size"), human_yes=("human", "mean"),
                                                detector_yes=("detector", "mean")).round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--model", default="sd14")
    ap.add_argument("--concepts", default="vangogh,parachute")
    ap.add_argument("--stratified", action="store_true")
    a = ap.parse_args()
    make(a.n, a.model, a.concepts.split(","), a.stratified) if a.cmd == "make" else score()
