"""childcare-emotion: the expression on each face, and the state over a time window."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from ..common import (PALETTE, Result, add_common_args, contact_sheet, draw_boxes,
                      emit, load_input, source_of)
from .model import ExpressionModel, FaceDetector, Tracker, crop_with_margin, window_summary

TASK = "emotion"
STATE_COLORS = {"happy": (0, 158, 115), "neutral": (0, 114, 178), "sad": (213, 94, 0)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="childcare-emotion", description=__doc__)
    add_common_args(parser)
    parser.add_argument("--window", type=float, default=30.0,
                        help="length of the aggregation window in seconds (default 30)")
    parser.add_argument("--min-face", type=int, default=24, help="smallest face to classify, px")
    parser.add_argument("--detector", default="yunet", choices=["yunet", "haar"],
                        help="yunet (default, needs models/) or haar (bundled with OpenCV)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    source = source_of(args)

    started = time.time()
    frames, kind = load_input(source, fps=args.fps, max_frames=args.max_frames)
    detector = FaceDetector(kind=args.detector)
    model = ExpressionModel(device=args.device)
    tracker = Tracker()

    faces = []
    panels = []
    for frame in frames:
        boxes = detector.detect(frame.image, min_size=args.min_face)
        ids = tracker.update(boxes)
        overlay = []
        for box, track_id in zip(boxes, ids):
            face = crop_with_margin(frame.image, box)
            if min(face.size) < 12:
                continue
            prediction = model.predict(face)
            faces.append({
                "time": round(frame.time, 2),
                "track": track_id,
                "box": [int(v) for v in box],
                "expression": prediction["expression"],
                "confidence": prediction["confidence"],
                "states": prediction["states"],
                "top": prediction["top"],
            })
            overlay.append({
                "box": [box[0], box[1], box[0] + box[2], box[1] + box[3]],
                "label": f"#{track_id} {prediction['expression']} {prediction['confidence']:.2f}",
                "color": STATE_COLORS[max(prediction["states"], key=prediction["states"].get)],
            })
        if overlay and len(panels) < 4:
            panels.append((f"t={frame.time:.1f}s  {len(overlay)} face(s)",
                           draw_boxes(frame.image, overlay)))

    windows = window_summary(faces, args.window)
    by_track = {}
    for face in faces:
        entry = by_track.setdefault(face["track"], {"track": face["track"], "frames": 0,
                                                    "weight": {"happy": 0.0, "neutral": 0.0, "sad": 0.0}})
        entry["frames"] += 1
        for state, prob in face["states"].items():
            entry["weight"][state] += prob * face["confidence"]
    tracks = []
    for entry in by_track.values():
        total = sum(entry["weight"].values()) or 1.0
        shares = {k: round(v / total, 4) for k, v in entry["weight"].items()}
        tracks.append({"track": entry["track"], "frames": entry["frames"],
                       "share": shares, "state": max(shares, key=shares.get)})

    payload = {
        "task": TASK,
        "input": source,
        "kind": kind,
        "model": "trpakov/vit-face-expression, rolled up to happy / neutral / sad",
        "detector": f"YuNet (opencv_zoo) + trpakov/vit-face-expression" if args.detector == "yunet"
                    else "OpenCV Haar frontal-face cascade + trpakov/vit-face-expression",
        "window_seconds": args.window,
        "frames_analysed": len(frames),
        "faces": faces,
        "tracks": sorted(tracks, key=lambda item: item["track"]),
        "windows": windows,
        "state": windows[-1]["state"] if windows else None,
        "seconds": round(time.time() - started, 2),
    }

    media = []
    if args.out and panels:
        path = Path(args.out) / f"{TASK}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        contact_sheet(panels, columns=2).save(path)
        media.append(path)

    if not faces:
        text = "no faces detected in this input"
    else:
        state = payload["state"]
        top = max(faces, key=lambda face: face["confidence"])
        text = (f"{len(faces)} face detection(s) over {len(frames)} frame(s), "
                f"{len(tracks)} track(s); window state: {state}\n"
                f"  strongest single face: {top['expression']} {top['confidence']:.2f} at t={top['time']:.1f}s")
    return emit(Result(TASK, payload, media), args.out, args.json, text)


if __name__ == "__main__":
    raise SystemExit(main())
