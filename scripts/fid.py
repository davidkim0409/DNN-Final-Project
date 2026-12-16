"""FID / KID of generated COCO images against 2,000 real COCO val2014 images (clean-fid, Inception-v3).

Usage: python scripts/fid.py
Reference: data/coco_fid_ref/512 (center-cropped, 512 px; built from data/prompts/coco_fid.csv URLs).
Scores every outputs/images/<model>/<edit>/<comp>/coco_fid cell; features are cached per cell in
outputs/metrics/fid_feats/. Writes outputs/metrics/fid.csv (KID x 1e3). fid_sd: bootstrap standard deviation over the generated images
(reference set fixed, 50 resamples), to judge whether two cells differ by more than sampling noise.
Only the spread is used: resampling with replacement duplicates images, which biases bootstrap FID upward
(about +11 here), so percentile intervals do not contain the point estimate.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from cleanfid import fid

from ecq.experiment import OUT, ROOT

REF = ROOT / "data" / "coco_fid_ref" / "512"
FEATS = OUT / "metrics" / "fid_feats"


def feats(model, path, key):
    f = FEATS / f"{key}.npy"
    n = len(list(path.glob("*.png")))
    if f.exists():
        x = np.load(f)
        if len(x) == n:
            return x
    x = fid.get_folder_features(str(path), model=model, num_workers=8, batch_size=64,
                                device=torch.device("cuda"), mode="clean", verbose=False)
    np.save(f, x)
    return x


def fid_sd(g, mu_r, sig_r, reps=50, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        x = g[rng.integers(0, len(g), len(g))]
        vals.append(fid.frechet_distance(x.mean(0), np.cov(x, rowvar=False), mu_r, sig_r))
    return float(np.std(vals))


def main():
    argparse.ArgumentParser(description="FID/KID of every coco_fid cell (no options).").parse_args()
    FEATS.mkdir(parents=True, exist_ok=True)
    model = fid.build_feature_extractor("clean", torch.device("cuda"))
    ref = feats(model, REF, "ref_coco2k")
    mu_r, sig_r = ref.mean(0), np.cov(ref, rowvar=False)
    rows = []
    for d in sorted((OUT / "images").glob("*/*/*/coco_fid")):
        m, eid, comp = d.parts[-4:-1]
        g = feats(model, d, f"{m}__{eid}__{comp}")
        if len(g) < 2000:
            print(f"skip {m} {eid} {comp}: {len(g)} images"); continue
        sd = fid_sd(g, mu_r, sig_r)
        rows.append({"model": m, "edit": eid, "comp": comp, "n": len(g),
                     "fid": fid.frechet_distance(g.mean(0), np.cov(g, rowvar=False), mu_r, sig_r),
                     "fid_sd": sd,
                     "kid_x1e3": 1e3 * fid.kernel_distance(g, ref)})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics" / "fid.csv", index=False)
    print(df.to_string(index=False, float_format="%.2f"))


if __name__ == "__main__":
    main()
