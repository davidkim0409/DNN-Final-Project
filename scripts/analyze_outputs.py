"""Output-space survival of every saved edit on real prompt tokens (see ecq/analysis/output_delta.py).

Usage: python scripts/analyze_outputs.py --model sd14 [--comps w8,w4g128,w4,w3g128,pl30,pl50]
Writes outputs/metrics/output_delta_<model>.csv: one row per edit x promptset x compression,
weighted over the edited to_k / to_v tensors by ||dW C||.
"""
import argparse

import pandas as pd
import torch
from safetensors.torch import load_file

from ecq.analysis.output_delta import output_survival
from ecq.experiment import EDITS, OUT, load_prompts
from ecq.models import cross_attn_kv, denoiser, encode_text, is_pixart, load_pipeline, token_lengths, xattn_input


@torch.no_grad()
def token_matrix(pipe, prompts):
    """All tokens cross-attention sees: CLIP attends to padding too, T5 padding is masked out."""
    rows = []
    for i in range(0, len(prompts), 16):
        chunk = prompts[i:i + 16]
        e = xattn_input(pipe, encode_text(pipe, chunk))
        if is_pixart(pipe):
            rows += [e[j, :n] for j, n in enumerate(token_lengths(pipe, chunk))]
        else:
            rows += list(e)
    return torch.cat(rows).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sd14")
    ap.add_argument("--comps", default="w8,w4g128,w4,w3g128,pl30,pl50")
    args = ap.parse_args()
    pipe = load_pipeline(args.model)
    kv = {n + ".weight": m.weight.detach() for n, m in cross_attn_kv(denoiser(pipe)).items()}
    tokens = {}

    rows = []
    for f in sorted((EDITS / args.model).glob("*/*.safetensors")):
        concept, method = f.parent.name, f.stem
        edit = load_file(str(f), device="cuda")
        for ps in (concept, f"{concept}_neighbors"):
            if ps not in tokens:
                tokens[ps] = token_matrix(pipe, list(load_prompts(ps).prompt))
            C = tokens[ps]
            for comp in args.comps.split(","):
                per = [output_survival(kv[n], edit[n], C, comp) for n in kv if n in edit]
                per = [r for r in per if r]
                tot = sum(r["_w"] for r in per)
                agg = {k: sum(r[k] * r["_w"] for r in per) / tot for k in per[0] if k != "_w"}
                rows.append({"model": args.model, "concept": concept, "method": method,
                             "promptset": "concept" if ps == concept else "neighbors", "comp": comp,
                             "n_tensors": len(per), **agg})
        print(f"{concept}/{method} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics" / f"output_delta_{args.model}.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(df[df.promptset == "concept"].to_string(index=False))
        print(df[df.promptset == "neighbors"].groupby(["concept", "method"]).edit_out.mean().to_string())


if __name__ == "__main__":
    main()
