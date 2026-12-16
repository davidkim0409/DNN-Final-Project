"""Score every cached image, then build the result tables.

Usage: python scripts/evaluate.py [--model sd14] [--style-min-p 0 --tag argmax]
Per-image scores are cached in outputs/metrics/per_image/<model>__<edit>__<comp>__<promptset>.csv
(recomputed only when the number of images changed), so a rerun takes about 20 seconds.

Detection rule (ecq.eval.concept.apply_rule): the target must be the detector's top-1 class, and for
style concepts its probability must also exceed the concept's `min_p` (0.8 for Van Gogh, chosen on the
SD 1.4 hand labels and validated on the PixArt ones; see scripts/spotcheck.py). --style-min-p 0 --tag argmax
writes the top-1-only sensitivity tables (cells_argmax.csv, recovery_argmax.csv).

Tables:
  outputs/metrics/cells.csv     one row per (model, edit, comp, promptset): detection rate / CLIP-score + 95% CI
  outputs/metrics/recovery.csv  one row per (model, concept, method, comp): erased-concept detection,
                                recovery (+CI), neighbor preservation, COCO CLIP-score
"""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from ecq.eval.concept import ClipModel, apply_rule, clip_score, make_detector, score_images
from ecq.eval.stats import mean_ci, recovery_ci
from ecq.experiment import OUT, concept_of, load_concepts, load_prompts, parse_edit_id, per_image_path

MET = OUT / "metrics"


def score_cell(d: Path, ps: str, concepts: dict, clip, dets: dict) -> pd.DataFrame:
    files = sorted(d.glob("*.png"))
    prompts = load_prompts(ps).set_index("pid")
    concept = concept_of(ps)
    if concept and concept not in dets:
        dets[concept] = make_detector(concepts[concept], clip)
    rows = []
    for i in range(0, len(files), 32):
        chunk = files[i:i + 32]
        ims = [Image.open(f).convert("RGB") for f in chunk]
        pids = [int(f.stem.split("_")[0]) for f in chunk]
        if concept is None:
            scores = clip_score(clip, ims, [prompts.loc[p, "prompt"] for p in pids])
            rows += [{"file": f.name, "pid": p, "clip_score": s} for f, p, s in zip(chunk, pids, scores)]
        else:
            res = score_images(dets[concept], ims, [prompts.loc[p, "label"] for p in pids])
            rows += [{"file": f.name, "pid": p, **r} for f, p, r in zip(chunk, pids, res)]
    return pd.DataFrame(rows)


def keep_other_models(df: pd.DataFrame, path: Path, model: str | None) -> pd.DataFrame:
    """With --model, rewrite only that model's rows of an existing table."""
    if model and path.exists():
        old = pd.read_csv(path, keep_default_na=False, na_values=[""])
        df = pd.concat([old[old.model != model], df], ignore_index=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--style-min-p", type=float, default=None, help="override the config's min_p (0 = top-1 only)")
    ap.add_argument("--tag", default="", help="suffix for the output tables, e.g. argmax")
    args = ap.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""
    concepts = load_concepts()
    (MET / "per_image").mkdir(parents=True, exist_ok=True)
    clip, dets = ClipModel(), {}

    def per_image(model, eid, comp, ps):
        f = per_image_path(model, eid, comp, ps)
        return apply_rule(pd.read_csv(f), concepts.get(concept_of(ps)), args.style_min_p) if f.exists() else None

    cells = []
    for d in sorted((OUT / "images").glob("*/*/*/*")):
        model, eid, comp, ps = d.parts[-4:]
        if ps == "coco_fid" or (args.model and model != args.model):   # coco_fid: scored by scripts/fid.py
            continue
        n = len(list(d.glob("*.png")))
        if n == 0:
            continue
        cache = per_image_path(model, eid, comp, ps)
        if not cache.exists() or len(pd.read_csv(cache)) != n:
            score_cell(d, ps, concepts, clip, dets).to_csv(cache, index=False)
        df = per_image(model, eid, comp, ps)
        col = "clip_score" if ps == "coco" else "detected"
        m, lo, hi = mean_ci(df[col])
        concept, method = parse_edit_id(eid)
        cells.append({"model": model, "edit": eid, "concept": concept, "method": method, "comp": comp,
                      "promptset": ps, "n": n, "metric": col, "mean": m, "ci_lo": lo, "ci_hi": hi})
        print(f"{model} {eid:22s} {comp:7s} {ps:20s} n={n:4d} {col}={m:.3f} [{lo:.3f},{hi:.3f}]", flush=True)
    cells = pd.DataFrame(cells)
    keep_other_models(cells, MET / f"cells{sfx}.csv", args.model).to_csv(MET / f"cells{sfx}.csv", index=False)

    rec = []
    for (model, concept, method), _ in cells[cells.method != "orig"].groupby(["model", "concept", "method"]):
        eid = f"{concept}-{method}"
        base = per_image(model, eid, "fp16", concept)
        for comp in cells[(cells.model == model) & (cells.edit == eid)].comp.unique():
            a, c = per_image(model, eid, comp, concept), per_image(model, "orig", comp, concept)
            if a is None or base is None or c is None:
                continue
            r, rlo, rhi = recovery_ci(a.detected, base.detected, c.detected)
            nb = per_image(model, eid, comp, f"{concept}_neighbors")
            nb_o = per_image(model, "orig", comp, f"{concept}_neighbors")
            coco = per_image(model, eid, comp, "coco")
            rec.append({"model": model, "concept": concept, "method": method, "comp": comp,
                        "det_erased": a.detected.mean(), "det_erased_fp16": base.detected.mean(),
                        "det_orig": c.detected.mean(), "recovery": r, "rec_lo": rlo, "rec_hi": rhi,
                        "neighbor_acc": nb.detected.mean() if nb is not None else None,
                        "neighbor_acc_orig": nb_o.detected.mean() if nb_o is not None else None,
                        "coco_clip": coco.clip_score.mean() if coco is not None else None})
    rec = keep_other_models(pd.DataFrame(rec), MET / f"recovery{sfx}.csv", args.model)
    rec.to_csv(MET / f"recovery{sfx}.csv", index=False)
    if len(rec):
        with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
            print(rec.to_string(index=False))


if __name__ == "__main__":
    main()
