"""Action recognition with a Kinetics-400 3D CNN.

The notebook in ``Activity Recognition/`` fine-tuned a ResNet50 frame classifier on two
classes of its own video data. Those videos are not in this repository, so the shipped
model is the pretrained R2Plus1D-18 action recogniser: it reads motion across 16 frames
and reports the Kinetics classes it was trained on, which ``labels.py`` folds into
childcare activities. ``train.py`` fine-tunes a frame classifier the way the notebook did.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
from PIL import Image
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18
from torchvision.transforms import v2

CLIP_FRAMES = 16
MEAN = [0.43216, 0.394666, 0.37645]
STD = [0.22803, 0.22145, 0.216989]


class ActivityModel:
    """Wraps the Kinetics-400 action recogniser."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.weights = R2Plus1D_18_Weights.DEFAULT
        self.labels = list(self.weights.meta["categories"])
        self.model = r2plus1d_18(weights=self.weights).to(self.device).eval()
        self.preprocess = v2.Compose([
            v2.Resize(128, antialias=True),
            v2.CenterCrop(112),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(MEAN, STD),
        ])

    def _tensor(self, frames: Sequence[Image.Image]) -> torch.Tensor:
        prepared = [self.preprocess(v2.functional.to_image(frame)) for frame in frames]
        clip = torch.stack(prepared).permute(1, 0, 2, 3)  # (C, T, H, W)
        return clip.unsqueeze(0).to(self.device)

    def probs(self, frames: Sequence[Image.Image]) -> torch.Tensor:
        """The 400-class probability vector for one window of frames."""
        if not frames:
            raise ValueError("no frames given")
        if len(frames) < CLIP_FRAMES:  # a still, or a very short clip: repeat the last frame
            frames = list(frames) + [frames[-1]] * (CLIP_FRAMES - len(frames))
        frames = list(frames)[:CLIP_FRAMES]
        with torch.no_grad():
            logits = self.model(self._tensor(frames))
        return logits.softmax(dim=1)[0].cpu()

    def predict(self, frames: Sequence[Image.Image], top_k: int = 5) -> List[dict]:
        """Top-k Kinetics classes for one window of frames."""
        return top_from(self.probs(frames), self.labels, top_k)


def top_from(probs: torch.Tensor, labels: Sequence[str], top_k: int = 5) -> List[dict]:
    """Top-k classes out of a probability vector."""
    values, indices = probs.topk(top_k)
    return [
        {"label": labels[int(i)], "prob": round(float(v), 4)}
        for v, i in zip(values.tolist(), indices.tolist())
    ]


def windows(frames: Sequence, size: int = CLIP_FRAMES) -> List[Tuple[int, int]]:
    """Split sampled frames into non-overlapping windows of ``size``."""
    return [(start, min(start + size, len(frames))) for start in range(0, len(frames), size)]
