"""childcare-activity: what is happening in a clip or a frame."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from ..common import (Result, add_common_args, contact_sheet, draw_boxes, emit,
                      load_input, source_of)
from .labels import best_group, group_scores
from .model import CLIP_FRAMES, ActivityModel, top_from, windows

TASK = "activity"


def analyse(model: ActivityModel, frames, kind: str, source: str) -> dict:
    """Run the model over each window of sampled frames, then average the windows."""
    blocks = windows(frames, CLIP_FRAMES)
    per_window, window_probs = [], []
    for start, end in blocks:
        probs = model.probs([frame.image for frame in frames[start:end]])
        window_probs.append(probs)
        top = top_from(probs, model.labels, 5)
        per_window.append({
            "start": round(frames[start].time, 2),
            "end": round(frames[end - 1].time, 2),
            "frames": end - start,
            "top": top,
            "groups": group_scores(top),
        })
    mean_probs = torch.stack(window_probs).mean(dim=0)
    overall_top = top_from(mean_probs, model.labels, 5)
    overall_groups = group_scores(overall_top)
    activity = best_group(overall_groups)
    return {
        "task": TASK,
        "input": source,
        "kind": kind,
        "model": "r2plus1d_18, Kinetics-400 (torchvision)",
        "frames_sampled": len(frames),
        "activity": activity,
        "activity_confidence": overall_groups.get(activity, 0.0),
        "groups": overall_groups,
        "top": overall_top,
        "windows": per_window,
    }


def summary(payload: dict) -> str:
    lines = [
        f"activity: {payload['activity']} (group score {payload['activity_confidence']:.2f})",
        "  top Kinetics classes: "
        + ", ".join(f"{i['label']} {i['prob']:.2f}" for i in payload["top"][:3]),
    ]
    if payload["kind"] == "image":
        lines.append("  single frame: the model reads motion, so a still is repeated 16 times "
                     "and the result is weak evidence on its own")
    return "\n".join(lines)


def crop_to_person(frames, margin: float = 0.35) -> tuple[list, bool]:
    """Crop every frame to its largest person, which is what the model reads best.

    A wide playground frame shrunk to the model's 112 pixels loses the child entirely.
    The detector that ships with this repository finds the person first, so the action
    model sees the child rather than the trees. Returns the frames and whether the
    detector was available at all.
    """
    try:
        from ..detection.model import load as load_detector
        detector = load_detector()
    except SystemExit:
        return frames, False, [None] * len(frames)
    cropped, boxes_used = [], []
    for frame in frames:
        result = detector.predict(frame.image, conf=0.2, verbose=False)[0]
        boxes = sorted(result.boxes.xyxy.tolist(),
                       key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        if not boxes:
            cropped.append(frame)
            boxes_used.append(None)
            continue
        x1, y1, x2, y2 = boxes[0]
        dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
        box = (int(max(0, x1 - dx)), int(max(0, y1 - dy)),
               int(min(frame.image.width, x2 + dx)), int(min(frame.image.height, y2 + dy)))
        cropped.append(type(frame)(frame.index, frame.time, frame.image.crop(box)))
        boxes_used.append(box)
    return cropped, True, boxes_used


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="childcare-activity", description=__doc__)
    add_common_args(parser)
    parser.add_argument("--device", default="cpu", help="torch device (default cpu)")
    parser.add_argument("--no-crop", action="store_true",
                        help="read the whole frame instead of cropping to the largest person")
    args = parser.parse_args(argv)
    source = source_of(args)

    started = time.time()
    frames, kind = load_input(source, fps=args.fps, max_frames=args.max_frames)
    cropped, used_detector, crop_boxes = (frames, False, [None] * len(frames))
    if not args.no_crop:
        cropped, used_detector, crop_boxes = crop_to_person(frames)
    model = ActivityModel(device=args.device)
    payload = analyse(model, cropped, kind, source)
    payload["cropped_to_person"] = used_detector
    payload["seconds"] = round(time.time() - started, 2)

    media = []
    if args.out:
        panels = []
        top = payload["top"][0]
        middle = frames[len(frames) // 2]
        box = crop_boxes[len(frames) // 2]
        shown = middle.image
        if box:
            shown = draw_boxes(shown, [{"box": box, "label": "person crop",
                                        "color": (230, 159, 0)}])
        panels.append((f"t={middle.time:.1f}s  {top['label']} {top['prob']:.2f} on the crop",
                       shown))
        path = Path(args.out) / f"{TASK}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        contact_sheet(panels, columns=2).save(path)
        media.append(path)

    return emit(Result(TASK, payload, media), args.out, args.json, summary(payload))


if __name__ == "__main__":
    raise SystemExit(main())
