"""Shared plumbing: reading an image or a clip, drawing, and writing results."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CLIP_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".ogv", ".m4v"}

PALETTE = [
    (230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66),
    (0, 114, 178), (213, 94, 0), (204, 121, 167), (120, 120, 120),
]


@dataclass
class Frame:
    """One decoded frame and where it sat in the clip."""

    index: int
    time: float
    image: Image.Image


@dataclass
class Result:
    """What every task entry point returns."""

    task: str
    payload: dict
    media: List[Path] = field(default_factory=list)


def is_clip(path: str | Path) -> bool:
    return Path(path).suffix.lower() in CLIP_SUFFIXES


def load_image(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def sample_frames(path: str | Path, fps: float = 2.0, max_frames: int = 32) -> List[Frame]:
    """Decode a clip at roughly ``fps``, stopping at ``max_frames``."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open clip: {path}")
    native = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(native / max(fps, 1e-6))))
    frames: List[Frame] = []
    index = 0
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        if index % step == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(Frame(len(frames), index / native, Image.fromarray(rgb)))
        index += 1
    cap.release()
    if not frames:
        raise SystemExit(f"no frames decoded from {path}")
    return frames


def load_input(path: str | Path, fps: float = 2.0, max_frames: int = 32) -> Tuple[List[Frame], str]:
    """Return the frames of the input and whether it was an image or a clip."""
    if is_clip(path):
        return sample_frames(path, fps=fps, max_frames=max_frames), "clip"
    return [Frame(0, 0.0, load_image(path))], "image"


def fit(image: Image.Image, max_side: int) -> Image.Image:
    """Downscale so the longest side is at most ``max_side``."""
    if max(image.size) <= max_side:
        return image
    scale = max_side / max(image.size)
    return image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.LANCZOS)


def draw_boxes(image: Image.Image, items: Sequence[dict], width: int = 3) -> Image.Image:
    """Draw boxes and labels. Each item: box=(x1,y1,x2,y2), label=str, color=tuple."""
    out = image.copy()
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=max(14, round(max(out.size) / 45)))
    for item in items:
        x1, y1, x2, y2 = [float(v) for v in item["box"]]
        color = tuple(item.get("color", PALETTE[0]))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        label = item.get("label", "")
        if label:
            left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
            th, tw = bottom - top, right - left
            ty = y1 - th - 6 if y1 - th - 6 > 0 else y1 + 2
            draw.rectangle([x1, ty, x1 + tw + 8, ty + th + 6], fill=color)
            draw.text((x1 + 4, ty + 3), label, fill=(255, 255, 255), font=font)
    return out


def contact_sheet(panels: Sequence[Tuple[str, Image.Image]], columns: int = 2,
                  cell_width: int = 520) -> Image.Image:
    """Lay annotated frames out in a grid with a caption under each one."""
    if not panels:
        raise SystemExit("nothing to draw")
    rows = (len(panels) + columns - 1) // columns
    prepared = []
    for caption, image in panels:
        scaled = fit(image, cell_width)
        prepared.append((caption, scaled))
    cell_h = max(im.height for _, im in prepared) + 34
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    for i, (caption, image) in enumerate(prepared):
        r, c = divmod(i, columns)
        x = c * cell_width + (cell_width - image.width) // 2
        y = r * cell_h + 6
        sheet.paste(image, (x, y))
        draw.text((c * cell_width + 8, y + image.height + 8), caption, fill=(30, 30, 30), font=font)
    return sheet


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_json(payload: dict, path: str | Path) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def emit(result: Result, out_dir: str | Path | None, as_json: bool, summary: str) -> int:
    """Print the human summary (or the JSON) and write ``result.json``."""
    written: List[Path] = []
    if out_dir:
        target = ensure_dir(out_dir) / f"{result.task}.json"
        written.append(save_json(result.payload, target))
        result.media.extend(written)
    if as_json:
        print(json.dumps(result.payload, indent=2))
    else:
        print(summary)
        for path in result.media:
            print(f"  wrote {path}")
    return 0


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Flags every task entry point shares."""
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="path to a single image")
    source.add_argument("--clip", help="path to a short video clip")
    parser.add_argument("--out", default=None, help="directory for the annotated output and JSON")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument("--fps", type=float, default=2.0, help="frames per second sampled from a clip")
    parser.add_argument("--max-frames", type=int, default=32, help="cap on frames sampled from a clip")
    return parser


def source_of(args: argparse.Namespace) -> str:
    return args.image or args.clip


def die(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2
