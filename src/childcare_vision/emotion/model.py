"""Facial expression: find the faces, then classify each one.

The notebook in ``Feelings Recognition/`` sets out the plan (happy, sad and neutral for
each child, aggregated over a 30 second window) but carries no model. This module does
what it describes: a face detector, a pretrained expression classifier, and a windowed
roll-up of the per-face predictions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_NAME = "trpakov/vit-face-expression"
REPO_ROOT = Path(__file__).resolve().parents[3]
YUNET_WEIGHTS = REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"

# The notebook asks for three states. The classifier answers with seven; the roll-up
# below is the fixed mapping from its seven to those three.
THREE_STATES = {"happy": "happy", "neutral": "neutral", "surprise": "neutral",
                "sad": "sad", "angry": "sad", "disgust": "sad", "fear": "sad"}


class FaceDetector:
    """YuNet when its weights are in the repository, OpenCV's Haar cascade otherwise.

    The notebook used Haar. Haar misses faces that are small, turned or partly hidden,
    which is most of a nursery frame, so YuNet is the default and Haar stays as a
    fallback that needs no weights file.
    """

    def __init__(self, kind: str = "yunet", score_threshold: float = 0.6,
                 max_side: int = 1000) -> None:
        self.kind = kind
        self.score_threshold = score_threshold
        self.max_side = max_side
        if kind == "yunet":
            weights = YUNET_WEIGHTS
            if not weights.is_file():
                raise SystemExit(f"no YuNet weights at {weights}; pass --detector haar to use "
                                 "OpenCV's bundled cascade instead")
            self.detector = cv2.FaceDetectorYN.create(
                str(weights), "", (320, 320), score_threshold, 0.3, 5000)
        elif kind == "haar":
            if not hasattr(cv2, "CascadeClassifier"):
                raise SystemExit("this OpenCV build has no Haar cascade support; "
                                 "use --detector yunet, or install OpenCV 4.x")
            path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.cascade = cv2.CascadeClassifier(path)
            if self.cascade.empty():
                raise SystemExit(f"could not load the face cascade at {path}")
        else:
            raise SystemExit(f"unknown detector: {kind}")

    def detect(self, image: Image.Image, min_size: int = 24) -> List[Tuple[int, int, int, int]]:
        array = np.array(image)
        scale = min(1.0, self.max_side / max(array.shape[:2]))
        if scale < 1.0:
            array = cv2.resize(array, (int(array.shape[1] * scale), int(array.shape[0] * scale)))
        if self.kind == "yunet":
            self.detector.setInputSize((array.shape[1], array.shape[0]))
            _, faces = self.detector.detect(cv2.cvtColor(array, cv2.COLOR_RGB2BGR))
            if faces is None:
                return []
            boxes = []
            for face in faces:
                x, y, w, h = [float(v) / scale for v in face[:4]]
                if min(w, h) >= min_size:
                    boxes.append((int(x), int(y), int(w), int(h)))
            return boxes
        gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
        found = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(min_size, min_size))
        return [(int(x / scale), int(y / scale), int(w / scale), int(h / scale)) for x, y, w, h in found]


class ExpressionModel:
    """Vision transformer fine-tuned on seven facial expressions."""

    def __init__(self, device: str = "cpu", name: str = MODEL_NAME) -> None:
        self.device = torch.device(device)
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModelForImageClassification.from_pretrained(name).to(self.device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(len(self.model.config.id2label))]

    def predict(self, face: Image.Image, top_k: int = 3) -> dict:
        inputs = self.processor(images=face.convert("RGB"), return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = logits.softmax(dim=1)[0].cpu()
        values, indices = probs.topk(min(top_k, len(self.labels)))
        states = {state: 0.0 for state in ("happy", "neutral", "sad")}
        for index, prob in enumerate(probs.tolist()):
            states[THREE_STATES[self.labels[index]]] += prob
        return {
            "expression": self.labels[int(indices[0])],
            "confidence": round(float(values[0]), 4),
            "top": [{"label": self.labels[int(i)], "prob": round(float(v), 4)}
                    for v, i in zip(values.tolist(), indices.tolist())],
            "states": {k: round(v, 4) for k, v in states.items()},
        }


def crop_with_margin(image: Image.Image, box: Sequence[int], margin: float = 0.15) -> Image.Image:
    x, y, w, h = [float(v) for v in box]
    dx, dy = w * margin, h * margin
    left, top = max(0, x - dx), max(0, y - dy)
    right, bottom = min(image.width, x + w + dx), min(image.height, y + h + dy)
    return image.crop((int(left), int(top), int(right), int(bottom)))


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2, bx2, by2 = ax1 + aw, ay1 + ah, bx1 + bw, by1 + bh
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class Tracker:
    """Keeps a face id across frames by box overlap. No re-identification."""

    def __init__(self, threshold: float = 0.3, max_missing: int = 2) -> None:
        self.threshold = threshold
        self.max_missing = max_missing
        self.tracks: Dict[int, dict] = {}
        self.next_id = 1

    def update(self, boxes: Sequence[Sequence[int]]) -> List[int]:
        ids: List[int] = []
        used = set()
        for box in boxes:
            best_id, best_overlap = None, self.threshold
            for track_id, track in self.tracks.items():
                if track_id in used:
                    continue
                overlap = iou(box, track["box"])
                if overlap >= best_overlap:
                    best_id, best_overlap = track_id, overlap
            if best_id is None:
                best_id = self.next_id
                self.next_id += 1
            self.tracks[best_id] = {"box": box, "missing": 0}
            used.add(best_id)
            ids.append(best_id)
        for track_id in list(self.tracks):
            if track_id not in used:
                self.tracks[track_id]["missing"] += 1
                if self.tracks[track_id]["missing"] > self.max_missing:
                    del self.tracks[track_id]
        return ids


def window_summary(faces: Sequence[dict], window_seconds: float) -> List[dict]:
    """Roll per-face predictions up into fixed windows, the way the notebook describes."""
    if not faces:
        return []
    windows: Dict[int, List[dict]] = {}
    for face in faces:
        windows.setdefault(int(face["time"] // window_seconds), []).append(face)
    out = []
    for index in sorted(windows):
        group = windows[index]
        weight = {"happy": 0.0, "neutral": 0.0, "sad": 0.0}
        for face in group:
            for state, prob in face["states"].items():
                weight[state] += prob * face["confidence"]
        total = sum(weight.values()) or 1.0
        shares = {k: round(v / total, 4) for k, v in weight.items()}
        out.append({
            "start": round(index * window_seconds, 2),
            "end": round((index + 1) * window_seconds, 2),
            "faces": len(group),
            "share": shares,
            "state": max(shares, key=shares.get),
        })
    return out
