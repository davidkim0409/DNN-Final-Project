"""Build prompt-set CSVs (pid, prompt, label) from configs/concepts.yaml and COCO captions.

data/prompts/<concept>.csv            erased-concept prompts (label = concept target)
data/prompts/<concept>_neighbors.csv  collateral-damage prompts (label = their own artist / ImageNet idx)
data/prompts/coco.csv                 300 COCO Karpathy-test captions (CLIP-score)
data/prompts/coco_fid.csv             2000 captions + image URLs (FID/KID reference, P2)
"""
from pathlib import Path

import pandas as pd
import yaml
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "prompts"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    concepts = yaml.safe_load(open(ROOT / "configs" / "concepts.yaml"))
    for name, c in concepts.items():
        label = c.get("target_label", c.get("imagenet_idx"))
        pd.DataFrame({"pid": range(len(c["prompts"])), "prompt": c["prompts"], "label": label}) \
            .to_csv(OUT / f"{name}.csv", index=False)
        nb = c["neighbors"]
        pd.DataFrame({"pid": range(len(nb)), "prompt": [p for p, _ in nb], "label": [l for _, l in nb]}) \
            .to_csv(OUT / f"{name}_neighbors.csv", index=False)

    f = hf_hub_download("yerevann/coco-karpathy", "data/test-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(f)
    df = df.sample(frac=1.0, random_state=0).reset_index(drop=True)      # fixed shuffle
    df["prompt"] = df["sentences"].map(lambda s: str(s[0]).strip())
    pd.DataFrame({"pid": range(300), "prompt": df["prompt"][:300], "label": ""}).to_csv(OUT / "coco.csv", index=False)
    pd.DataFrame({"pid": range(2000), "prompt": df["prompt"][:2000], "url": df["url"][:2000],
                  "filename": df["filename"][:2000]}).to_csv(OUT / "coco_fid.csv", index=False)
    for p in sorted(OUT.glob("*.csv")):
        print(p.name, len(pd.read_csv(p)))


if __name__ == "__main__":
    main()
