"""Kids and caregivers detection with the YOLOv8 weights trained for this repository.

The notebook trained YOLOv8s on the nursery dataset for 20 epochs. The weights it
produced are not in the repository, so ``models/kids_caregivers_yolov8n.pt`` was trained
here on the same public dataset (see ``docs/training.md`` for the exact command and the
metrics it printed).
"""

from __future__ import annotations

import os
from pathlib import Path

from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WEIGHTS = REPO_ROOT / "models" / "kids_caregivers_yolov8n.pt"


def resolve_weights(weights: str | None = None) -> Path:
    """Find the detector weights: flag, then environment, then the repository copy."""
    for candidate in (weights, os.environ.get("CHILDCARE_WEIGHTS"), DEFAULT_WEIGHTS):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise SystemExit(
        "no detector weights found. Pass --weights PATH, set CHILDCARE_WEIGHTS, or put "
        f"kids_caregivers_yolov8n.pt in {DEFAULT_WEIGHTS.parent} (see docs/training.md)"
    )


def load(weights: str | None = None) -> YOLO:
    return YOLO(str(resolve_weights(weights)))
