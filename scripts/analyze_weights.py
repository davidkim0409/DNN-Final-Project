"""Weight-space analysis of every saved edit (CPU, fp32).

Usage: python scripts/analyze_weights.py [--model sd14] [--comps w8,w4g128,w4,w3g128,pl10,pl20,pl30,pl50]
Writes outputs/metrics/weight_delta_<model>.csv (one row per edit x compression, norm-weighted over tensors).
"""
import argparse

import pandas as pd
from safetensors.torch import load_file

from ecq.analysis.weight_delta import edit_survival
from ecq.experiment import EDITS, OUT
from ecq.models import load_denoiser


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sd14")
    ap.add_argument("--comps", default="w8,w4g128,w4,w3g128,pl10,pl20,pl30,pl50")
    args = ap.parse_args()
    orig = dict(load_denoiser(args.model).named_parameters())     # U-Net or transformer

    rows = []
    for f in sorted((EDITS / args.model).glob("*/*.safetensors")):
        concept, method = f.parent.name, f.stem
        edit = load_file(str(f))
        # only weight matrices that actually changed (biases / norms are not quantized)
        names = [n for n in edit if n.endswith(".weight") and edit[n].dim() >= 2
                 and (edit[n].float() - orig[n].detach().float()).abs().max() > 0]
        for comp in args.comps.split(","):
            per = [(edit_survival(orig[n].detach(), edit[n], comp), (edit[n].float() - orig[n].detach().float()).norm())
                   for n in names]
            per = [(r, w) for r, w in per if r]
            tot = sum(float(w) for _, w in per)
            agg = {k: sum(r[k] * float(w) for r, w in per) / tot for k in per[0][0]}   # weighted by ||dW||
            rows.append({"model": args.model, "concept": concept, "method": method, "comp": comp,
                         "n_tensors": len(per), **agg})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics" / f"weight_delta_{args.model}.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
