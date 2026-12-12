"""Clothing segmentation, and the similarity pass the notebook ran with ResNet50 features.

``clothing.ipynb`` has two halves. The similarity half works: crop the person, take the
ResNet50 pooled features, compare with cosine similarity. The segmentation half is
entirely commented out. This module ships the segmentation (a SegFormer fine-tuned on the
ATR clothing set) and reuses the notebook's feature-and-cosine idea on the garment crops,
so the comparison is between garments rather than between whole people.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

SEGMENTER = "mattmdjaga/segformer_b2_clothes"

# The 18 ATR classes the segmenter knows, split into what counts as clothing and what does not.
GARMENTS = ["Upper-clothes", "Skirt", "Pants", "Dress", "Belt", "Left-shoe", "Right-shoe",
            "Bag", "Hat", "Scarf", "Sunglasses"]
IGNORED = ["Background", "Hair", "Face", "Left-leg", "Right-leg", "Left-arm", "Right-arm"]

COLORS: Dict[str, tuple] = {
    "Upper-clothes": (230, 159, 0), "Skirt": (86, 180, 233), "Pants": (0, 114, 178),
    "Dress": (204, 121, 167), "Belt": (240, 228, 66), "Left-shoe": (0, 158, 115),
    "Right-shoe": (0, 158, 115), "Bag": (213, 94, 0), "Hat": (120, 120, 120),
    "Scarf": (255, 105, 180), "Sunglasses": (60, 60, 60),
}


@dataclass
class Garment:
    label: str
    area: int
    coverage: float
    box: List[int]
    mean_rgb: List[int]
    embedding: np.ndarray | None = None

    def to_json(self) -> dict:
        return {"label": self.label, "area_px": self.area, "coverage": round(self.coverage, 4),
                "box": self.box, "mean_rgb": self.mean_rgb}


class ClothingSegmenter:
    """SegFormer B2 fine-tuned on ATR clothing classes."""

    def __init__(self, device: str = "cpu", name: str = SEGMENTER) -> None:
        self.device = torch.device(device)
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(name).to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def label_map(self, image: Image.Image, max_side: int = 768) -> tuple[np.ndarray, Image.Image]:
        """Per-pixel class ids at the resolution of the returned (possibly resized) image."""
        working = image
        if max(image.size) > max_side:
            scale = max_side / max(image.size)
            working = image.resize((int(image.width * scale), int(image.height * scale)), Image.LANCZOS)
        inputs = self.processor(images=working, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        upsampled = torch.nn.functional.interpolate(
            logits, size=(working.height, working.width), mode="bilinear", align_corners=False)
        return upsampled.argmax(dim=1)[0].cpu().numpy(), working


class GarmentEmbedder:
    """The notebook's features: pooled ResNet50 activations, compared with cosine."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = torch.device(device)
        weights = ResNet50_Weights.IMAGENET1K_V2
        self.weights = weights
        self.model = resnet50(weights=weights).to(self.device).eval()
        # Everything up to and including the global pool, the tensor the notebook hooked.
        self.trunk = torch.nn.Sequential(*list(self.model.children())[:-1]).to(self.device)
        self.transform = weights.transforms()

    def embed(self, image: Image.Image, mask: np.ndarray | None = None) -> np.ndarray:
        if mask is not None:
            array = np.array(image).copy()
            array[~mask] = array[~mask].mean(axis=0) if (~mask).any() else array[~mask]
            image = Image.fromarray(array)
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pooled = self.trunk(tensor).flatten(1)[0].cpu().numpy()
        return pooled / (np.linalg.norm(pooled) + 1e-8)


def extract_garments(image: Image.Image, labels: np.ndarray,
                     min_coverage: float = 0.005) -> List[Garment]:
    """One entry per clothing class present, largest instance per class."""
    height, width = labels.shape
    garments: List[Garment] = []
    array = np.array(image)
    for class_id in np.unique(labels):
        name = SEGMENTER_MAP.get(int(class_id))
        if name not in GARMENTS:
            continue
        mask = labels == class_id
        area = int(mask.sum())
        coverage = area / (height * width)
        if coverage < min_coverage:
            continue
        ys, xs = np.where(mask)
        box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        mean_rgb = [int(v) for v in array[mask].mean(axis=0)]
        garments.append(Garment(name, area, coverage, box, mean_rgb))
    garments.sort(key=lambda item: item.area, reverse=True)
    return garments


# Filled on first use from the model config, so the class ids always match the weights.
SEGMENTER_MAP: Dict[int, str] = {0: "Background", 1: "Hat", 2: "Hair", 3: "Sunglasses",
                                 4: "Upper-clothes", 5: "Skirt", 6: "Pants", 7: "Dress",
                                 8: "Belt", 9: "Left-shoe", 10: "Right-shoe", 11: "Face",
                                 12: "Left-leg", 13: "Right-leg", 14: "Left-arm",
                                 15: "Right-arm", 16: "Bag", 17: "Scarf"}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8))


def overlay(image: Image.Image, labels: np.ndarray, alpha: float = 0.55) -> Image.Image:
    """Colour the garment pixels over the original image."""
    base = np.array(image).astype(np.float32)
    canvas = base.copy()
    for class_id, name in SEGMENTER_MAP.items():
        if name not in GARMENTS:
            continue
        mask = labels == class_id
        if not mask.any():
            continue
        canvas[mask] = alpha * np.array(COLORS[name], dtype=np.float32) + (1 - alpha) * base[mask]
    return Image.fromarray(canvas.astype(np.uint8))


def silhouette(labels: np.ndarray) -> Image.Image:
    """A clean colour-coded segmentation map, no photograph underneath."""
    canvas = np.full((*labels.shape, 3), 245, dtype=np.uint8)
    for class_id, name in SEGMENTER_MAP.items():
        if name in GARMENTS:
            canvas[labels == class_id] = COLORS[name]
    return Image.fromarray(canvas)
