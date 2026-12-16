"""Concept detectors: is the erased concept visible in a generated image?

- style concepts:  CLIP ViT-L/14 zero-shot over a fixed artist list; detected if the target artist is top-1
                   AND its probability exceeds the concept's `min_p` (0.8 for Van Gogh; configs/concepts.yaml)
- object concepts: ImageNet ResNet-50 (torchvision V2 weights); detected if the target class is top-1
                   (the protocol of the ESD paper)
Per-image scores keep the raw top-1 decision and the label's probability, so the rule is applied at
read time (`apply_rule`) and can be changed without re-scoring.
"""
from __future__ import annotations

import pandas as pd
import torch
from PIL import Image

CLIP_ID = "openai/clip-vit-large-patch14"


class ClipModel:
    """Shared CLIP ViT-L/14 used for zero-shot style detection and CLIP-score."""

    def __init__(self, device="cuda"):
        from transformers import CLIPModel, CLIPProcessor
        self.device = device
        self.model = CLIPModel.from_pretrained(CLIP_ID, torch_dtype=torch.float16).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP_ID)

    @torch.no_grad()
    def image_features(self, images: list[Image.Image]) -> torch.Tensor:
        px = self.proc(images=images, return_tensors="pt")["pixel_values"].to(self.device, torch.float16)
        f = self.model.get_image_features(pixel_values=px)
        f = f if isinstance(f, torch.Tensor) else f.pooler_output
        return torch.nn.functional.normalize(f.float(), dim=-1)

    @torch.no_grad()
    def text_features(self, texts: list[str]) -> torch.Tensor:
        tok = self.proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        f = self.model.get_text_features(**tok)
        f = f if isinstance(f, torch.Tensor) else f.pooler_output
        return torch.nn.functional.normalize(f.float(), dim=-1)


class StyleDetector:
    """Zero-shot CLIP classifier over a fixed artist list."""

    def __init__(self, clip: ClipModel, artists: list[str], template: str = "a painting in the style of {}"):
        self.clip, self.labels = clip, artists
        self.text = clip.text_features([template.format(a) for a in artists])

    def probs(self, images) -> torch.Tensor:
        return (100.0 * self.clip.image_features(images) @ self.text.T).softmax(-1).cpu()

    def label_index(self, label) -> int:
        return self.labels.index(label)


class ObjectDetector:
    """ImageNet ResNet-50 classifier; labels are ImageNet class indices."""

    def __init__(self, device="cuda"):
        import torchvision
        w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
        self.model = torchvision.models.resnet50(weights=w).to(device).eval().half()
        self.tf, self.labels, self.device = w.transforms(), w.meta["categories"], device

    @torch.no_grad()
    def probs(self, images) -> torch.Tensor:
        x = torch.stack([self.tf(im.convert("RGB")) for im in images]).to(self.device).half()
        return self.model(x).float().softmax(-1).cpu()

    def label_index(self, label) -> int:
        return int(label)


def make_detector(concept_cfg: dict, clip: ClipModel | None = None, device="cuda"):
    if concept_cfg["type"] == "style":
        return StyleDetector(clip or ClipModel(device), concept_cfg["artists"])
    return ObjectDetector(device)


def score_images(detector, images, labels) -> list[dict]:
    """Per image: is `label` the top-1 class (detected), its probability (p_label), and the top-1 name.
    `labels` are the expected labels (artist name or ImageNet index), one per image."""
    out = []
    for p, label in zip(detector.probs(images), labels):
        li = detector.label_index(label)
        out.append({"detected": int(int(p.argmax()) == li), "p_label": float(p[li]),
                    "top1": detector.labels[int(p.argmax())]})
    return out


def apply_rule(df: pd.DataFrame, concept_cfg: dict | None, min_p: float | None = None) -> pd.DataFrame:
    """The detection rule on per-image scores: style concepts also need p_label > min_p
    (the concept's config value unless overridden; 0 = plain top-1). Objects and COCO sets are unchanged."""
    if concept_cfg is None or concept_cfg["type"] != "style":
        return df
    thr = concept_cfg.get("min_p", 0.0) if min_p is None else min_p
    return df.assign(detected=((df.detected == 1) & (df.p_label > thr)).astype(int))


@torch.no_grad()
def clip_score(clip: ClipModel, images, captions) -> list[float]:
    """CLIP-score = 100 * cos(image, caption), clipped at 0 (Hessel et al.)."""
    s = (clip.image_features(images) * clip.text_features(captions)).sum(-1) * 100
    return s.clamp(min=0).tolist()
