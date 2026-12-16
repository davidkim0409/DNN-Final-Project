"""Build the FID reference set: the 2,000 real COCO val2014 images listed in data/prompts/coco_fid.csv.

Usage: python scripts/make_fid_ref.py
Downloads each image from images.cocodataset.org into data/coco_fid_ref/raw/ (skips files already there),
then center-crops and resizes to 512 px (bicubic) into data/coco_fid_ref/512/, matching the generated images.
"""
import concurrent.futures as cf
import urllib.request

import pandas as pd
from PIL import Image

from ecq.experiment import ROOT

REF = ROOT / "data" / "coco_fid_ref"


def download(url, f):
    if f.exists() and f.stat().st_size > 0:
        return True
    try:
        urllib.request.urlretrieve(url, f)
        return True
    except Exception:
        return False


def center_crop_512(src, dst):
    im = Image.open(src).convert("RGB")
    w, h = im.size
    s = min(w, h)
    l, t = (w - s) // 2, (h - s) // 2
    im.crop((l, t, l + s, t + s)).resize((512, 512), Image.BICUBIC).save(dst)


def main():
    rows = pd.read_csv(ROOT / "data" / "prompts" / "coco_fid.csv")
    raw, out = REF / "raw", REF / "512"
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(16) as ex:
        ok = list(ex.map(download, rows.url, [raw / f for f in rows.filename]))
    print(f"downloaded {sum(ok)}/{len(rows)}")
    for f in sorted(raw.glob("*.jpg")):
        dst = out / f"{f.stem}.png"
        if not dst.exists():
            center_crop_512(f, dst)
    print(f"{len(list(out.glob('*.png')))} reference images in {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
