"""Experiment plumbing: configs, cache paths and edit creation.

Cache layout (everything is keyed so that runs are resumable and never mix settings):
  outputs/edits/<model>/<concept>/<method>.safetensors      the edited denoiser tensors (+ .json metadata)
  outputs/images/<model>/<edit>/<comp>/<promptset>/         one PNG per (prompt id, seed)
  outputs/metrics/per_image/<model>__<edit>__<comp>__<promptset>.csv
<edit> is "orig" or "<concept>-<method>"; <comp> is a compression spec (see ecq.compress).
Set ECQ_OUT=<dir> to write images, metrics, figures and logs elsewhere (e.g. the demo); edits are always
read from and saved to outputs/edits, so a separate output folder reuses the trained edits.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("ECQ_OUT", ROOT / "outputs")).resolve()
EDITS = ROOT / "outputs" / "edits"
CONFIGS = ROOT / "configs"

# prompt-set kind -> seeds; an experiment config overrides any of them ([] = skip), extra keys add sets
DEFAULT_PROMPTSETS = {"concept": [0, 1, 2, 3],     # 25 prompts x 4 seeds = 100 images per concept
                      "neighbors": [0, 1, 2, 3],   # 13 x 4 = 52 images (collateral damage)
                      "coco": [0]}                 # 300 captions (CLIP-score)


def load_concepts() -> dict:
    return yaml.safe_load(open(CONFIGS / "concepts.yaml"))


def load_methods() -> dict:
    return yaml.safe_load(open(CONFIGS / "methods.yaml"))


def load_config(path) -> dict:
    """An experiment config (configs/experiments/*.yaml) with the default prompt sets and batch size."""
    cfg = yaml.safe_load(open(path))
    cfg["promptsets"] = {**DEFAULT_PROMPTSETS, **cfg.get("promptsets", {})}
    cfg.setdefault("batch_size", 8)
    return cfg


def edit_id(concept: str | None, method: str) -> str:
    return "orig" if method == "orig" else f"{concept}-{method}"


def parse_edit_id(eid: str) -> tuple[str, str]:
    """(concept, method); ("", "orig") for the original model."""
    return ("", "orig") if eid == "orig" else tuple(eid.split("-", 1))


def edit_path(model: str, concept: str, method: str) -> Path:
    return EDITS / model / concept / f"{method}.safetensors"


def cell_dir(model: str, eid: str, comp: str, promptset: str) -> Path:
    return OUT / "images" / model / eid / comp / promptset


def per_image_path(model: str, eid: str, comp: str, promptset: str) -> Path:
    return OUT / "metrics" / "per_image" / f"{model}__{eid}__{comp}__{promptset}.csv"


def load_prompts(promptset: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "prompts" / f"{promptset}.csv", keep_default_na=False)


def concept_of(promptset: str) -> str | None:
    """The concept a prompt set tests ("vangogh_neighbors" -> "vangogh"); None for COCO sets."""
    return None if promptset.startswith("coco") else promptset.replace("_neighbors", "")


def promptsets_for(cfg: dict, concept: str | None) -> list[tuple[str, list[int]]]:
    """(prompt-set file name, seeds) needed for an edit. The original model gets every concept's sets."""
    ps = cfg["promptsets"]
    sets = []
    for c in (cfg["concepts"] if concept is None else [concept]):
        sets += [(c, ps["concept"]), (f"{c}_neighbors", ps["neighbors"])]
    sets.append(("coco", ps["coco"]))
    sets += [(name, seeds) for name, seeds in ps.items() if name not in DEFAULT_PROMPTSETS]   # e.g. coco_fid
    return [(name, seeds) for name, seeds in sets if seeds]


def erase(pipe, model: str, concept: str, method: str, log=print) -> tuple[list[str], dict]:
    """Apply an erasure method (configs/methods.yaml) to the pipeline's denoiser in place.
    Returns (edited parameter names, stats)."""
    from ecq.erase.esd import esd_erase
    from ecq.erase.uce import uce_erase

    mc = dict(load_methods()[method])
    algo = mc.pop("algo")
    c = load_concepts()[concept]
    t = time.time()
    if algo == "uce":
        names = uce_erase(pipe, c["erase"], c["guide"], c["preserve"], **mc)
        return names, {"sec": round(time.time() - t, 2)}
    if algo == "esdx":
        return esd_erase(pipe, model, c["esd_prompt"], log=log, **mc)
    raise ValueError(algo)


def ensure_edit(pipe, model: str, concept: str, method: str, log=print) -> Path:
    """Create the edit file for (model, concept, method) if it does not exist. Leaves the denoiser edited."""
    from ecq.models import denoiser, save_edit

    path = edit_path(model, concept, method)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    names, stats = erase(pipe, model, concept, method, log=log)
    meta = {"model": model, "concept": concept, "method": method, **load_methods()[method], **stats}
    save_edit(denoiser(pipe), names, path, meta)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    log(f"edit saved: {path.relative_to(ROOT)} {stats}")
    return path
