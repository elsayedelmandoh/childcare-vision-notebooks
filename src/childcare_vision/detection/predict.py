"""childcare-detect: find kids and caregivers in a frame or a clip."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from ..common import (PALETTE, Result, add_common_args, contact_sheet, draw_boxes,
                      emit, load_input, source_of)
from .model import load, resolve_weights

TASK = "detection"
COLORS = {"kids": PALETTE[0], "caregiver": PALETTE[1]}


def detect_frame(model, image, confidence: float) -> list[dict]:
    result = model.predict(image, conf=confidence, verbose=False)[0]
    names = result.names
    found = []
    for box in result.boxes:
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        label = str(names[int(box.cls)])
        found.append({
            "class": label,
            "confidence": round(float(box.conf), 4),
            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        })
    found.sort(key=lambda item: item["confidence"], reverse=True)
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="childcare-detect", description=__doc__)
    add_common_args(parser)
    parser.add_argument("--weights", default=None, help="detector weights (default: models/)")
    parser.add_argument("--confidence", type=float, default=0.25, help="minimum confidence")
    args = parser.parse_args(argv)
    source = source_of(args)

    started = time.time()
    weights = resolve_weights(args.weights)
    model = load(args.weights)
    frames, kind = load_input(source, fps=args.fps, max_frames=min(args.max_frames, 8))

    per_frame = []
    for frame in frames:
        detections = detect_frame(model, frame.image, args.confidence)
        counts = {"kids": 0, "caregiver": 0}
        for item in detections:
            counts[item["class"]] = counts.get(item["class"], 0) + 1
        per_frame.append({
            "time": round(frame.time, 2),
            "counts": counts,
            "detections": detections,
            "image": frame.image,
        })

    busiest = max(per_frame, key=lambda item: sum(item["counts"].values()))
    payload = {
        "task": TASK,
        "input": source,
        "kind": kind,
        "model": "YOLOv8n, fine-tuned on the nursery kids/caregiver dataset",
        "weights": str(weights.relative_to(Path.cwd()) if str(weights).startswith(str(Path.cwd())) else weights),
        "confidence_threshold": args.confidence,
        "frames_analysed": len(per_frame),
        "counts": busiest["counts"],
        "detections": busiest["detections"],
        "per_frame": [{k: v for k, v in item.items() if k != "image"} for item in per_frame],
        "seconds": round(time.time() - started, 2),
    }

    media = []
    if args.out:
        panels = []
        for item in per_frame[:4]:
            boxes = [{
                "box": det["box"],
                "label": f"{det['class']} {det['confidence']:.2f}",
                "color": COLORS.get(det["class"], PALETTE[3]),
            } for det in item["detections"]]
            caption = (f"t={item['time']:.1f}s  kids {item['counts'].get('kids', 0)}, "
                       f"caregiver {item['counts'].get('caregiver', 0)}")
            panels.append((caption, draw_boxes(item["image"], boxes)))
        path = Path(args.out) / f"{TASK}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        contact_sheet(panels, columns=2).save(path)
        media.append(path)

    kids, caregivers = payload["counts"].get("kids", 0), payload["counts"].get("caregiver", 0)
    summary = (f"kids: {kids}, caregiver: {caregivers} "
               f"(busiest of {len(per_frame)} frame(s), confidence >= {args.confidence})")
    if kids and not caregivers:
        summary += "\n  children present with no caregiver in this frame"
    return emit(Result(TASK, payload, media), args.out, args.json, summary)


if __name__ == "__main__":
    raise SystemExit(main())
