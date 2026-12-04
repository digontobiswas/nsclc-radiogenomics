"""2D tumour slices -> pretrained encoders (BiomedCLIP vision-language, ImageNet ResNet-50).

For each tumour the k axial slices with the largest mask area are cropped to a square around the
tumour bounding box (with context margin), windowed to the lung window, replicated to 3 channels
and resized to 224 px. Slice embeddings are mean-pooled into one tumour embedding.
"""
from __future__ import annotations

import numpy as np
import SimpleITK as sitk
import torch
from PIL import Image

from .concepts import CONCEPTS, prompts


def tumour_slices(ct: sitk.Image, mask: sitk.Image, k: int, margin: float, min_crop_mm: float,
                  window=(-1350, 150), size: int = 224) -> list[Image.Image]:
    a = sitk.GetArrayFromImage(ct).astype(np.float32)   # z, y, x (1 mm iso)
    m = sitk.GetArrayFromImage(mask) > 0
    area = m.sum(axis=(1, 2))
    zs = [z for z in np.argsort(-area)[:k] if area[z] > 0]
    ys, xs = np.where(m.any(axis=0))
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max((ys.max() - ys.min() + 1), (xs.max() - xs.min() + 1), min_crop_mm) * margin / 2
    lo, hi = window
    imgs = []
    for z in sorted(zs):
        sl = a[z]
        y0, y1 = int(round(cy - half)), int(round(cy + half))
        x0, x1 = int(round(cx - half)), int(round(cx + half))
        pad = max(0, -y0, -x0, y1 - sl.shape[0], x1 - sl.shape[1])
        if pad:
            sl = np.pad(sl, pad, constant_values=-1024)
            y0, y1, x0, x1 = y0 + pad, y1 + pad, x0 + pad, x1 + pad
        crop = sl[y0:y1, x0:x1]
        crop = np.clip((crop - lo) / (hi - lo), 0, 1) * 255
        im = Image.fromarray(crop.astype(np.uint8)).convert("RGB").resize((size, size), Image.BICUBIC)
        imgs.append(im)
    return imgs


class BiomedCLIPEncoder:
    name = "biomedclip"

    def __init__(self, hf_id: str):
        import open_clip

        self.model, self.preprocess = open_clip.create_model_from_pretrained(hf_id)
        self.tokenizer = open_clip.get_tokenizer(hf_id)
        self.model.eval()
        self._text_cache: dict = {}

    @torch.no_grad()
    def encode_images(self, imgs: list[Image.Image]) -> np.ndarray:
        x = torch.stack([self.preprocess(im) for im in imgs])
        f = self.model.encode_image(x)
        f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy()

    @torch.no_grad()
    def encode_text(self, texts: list[str]) -> np.ndarray:
        key = tuple(texts)
        if key not in self._text_cache:
            t = self.tokenizer(texts, context_length=256)
            f = self.model.encode_text(t)
            f = f / f.norm(dim=-1, keepdim=True)
            self._text_cache[key] = f.cpu().numpy()
        return self._text_cache[key]

    def concept_scores(self, slice_emb: np.ndarray, single: bool = False) -> dict[str, float]:
        """slice_emb: n_slices x d (L2-normalised). Returns concept -> score (mean over slices)."""
        scale = float(self.model.logit_scale.exp())
        out = {}
        for c in CONCEPTS:
            pos = self.encode_text(prompts(c, "pos", single))
            neg = self.encode_text(prompts(c, "neg", single))
            # mean over prompts of cosine sim, then contrast
            s = (slice_emb @ pos.T).mean(axis=1) - (slice_emb @ neg.T).mean(axis=1)
            out[f"concept_{c}"] = float(scale * s.mean())
        return out


class ResNet50Encoder:
    name = "resnet50"

    def __init__(self):
        import torchvision
        from torchvision import transforms as T

        w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
        self.model = torchvision.models.resnet50(weights=w)
        self.model.fc = torch.nn.Identity()
        self.model.eval()
        self.tf = T.Compose([T.Resize(224), T.ToTensor(),
                             T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    @torch.no_grad()
    def encode_images(self, imgs: list[Image.Image]) -> np.ndarray:
        x = torch.stack([self.tf(im) for im in imgs])
        return self.model(x).cpu().numpy()
