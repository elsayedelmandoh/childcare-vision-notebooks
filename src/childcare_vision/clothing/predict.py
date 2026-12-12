"""childcare-clothing: segment the clothing, then compare garments for similarity."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from PIL import Image

from ..common import Result, add_common_args, contact_sheet, emit, load_image, source_of
from .model import (SEGMENTER_MAP, ClothingSegmenter, Garment, GarmentEmbedder, cosine,
                    extract_garments, overlay, silhouette)

SEGMENTER_CLASS_ID = {name: class_id for class_id, name in SEGMENTER_MAP.items()}

TASK = "clothing"


def segment(segmenter: ClothingSegmenter, embedder: GarmentEmbedder, image: Image.Image,
            min_coverage: float) -> tuple[list[Garment], Image.Image, Image.Image]:
    labels, working = segmenter.label_map(image)
    garments = extract_garments(working, labels, min_coverage=min_coverage)
    for garment in garments:
        mask = labels == SEGMENTER_CLASS_ID[garment.label]
        crop = working.crop((garment.box[0], garment.box[1],
                             garment.box[2] + 1, garment.box[3] + 1))
        garment.embedding = embedder.embed(crop, mask[garment.box[1]:garment.box[3] + 1,
                                                     garment.box[0]:garment.box[2] + 1])
    return garments, overlay(working, labels), silhouette(labels)


def compare(first: list[Garment], second: list[Garment]) -> list[dict]:
    """Cosine similarity between the same garment class in two images."""
    out = []
    for garment in first:
        match = next((other for other in second if other.label == garment.label), None)
        if match is None or garment.embedding is None or match.embedding is None:
            continue
        out.append({
            "label": garment.label,
            "cosine": round(cosine(garment.embedding, match.embedding), 4),
            "area_px": [garment.area, match.area],
        })
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="childcare-clothing", description=__doc__)
    add_common_args(parser)
    parser.add_argument("--compare", default=None,
                        help="second image; report how similar its garments are to the first")
    parser.add_argument("--min-coverage", type=float, default=0.005,
                        help="ignore garment classes covering less than this share of the frame")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    source = source_of(args)

    started = time.time()
    segmenter = ClothingSegmenter(device=args.device)
    embedder = GarmentEmbedder(device=args.device)
    image = load_image(source)
    garments, overlay_image, silhouette_image = segment(segmenter, embedder, image, args.min_coverage)

    payload = {
        "task": TASK,
        "input": source,
        "model": "SegFormer B2 (ATR clothing), ResNet50 pooled features for the comparison",
        "garments": [garment.to_json() for garment in garments],
        "similarity": None,
        "seconds": None,
    }
    panels = [("segmentation", overlay_image), ("classes", silhouette_image)]

    if args.compare:
        second_image = load_image(args.compare)
        second_garments, second_overlay, _ = segment(segmenter, embedder, second_image, args.min_coverage)
        pairs = compare(garments, second_garments)
        weighted = sum(pair["cosine"] * pair["area_px"][0] for pair in pairs) / (
            sum(pair["area_px"][0] for pair in pairs) or 1.0)
        payload["compare"] = args.compare
        payload["garments_compare"] = [garment.to_json() for garment in second_garments]
        payload["similarity"] = {
            "pairs": pairs,
            "outfit_cosine": round(weighted, 4) if pairs else None,
        }
        panels = [("image A", overlay_image), ("image B", second_overlay),
                  ("classes A", silhouette_image)]

    payload["seconds"] = round(time.time() - started, 2)

    media = []
    if args.out:
        path = Path(args.out) / f"{TASK}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        contact_sheet(panels, columns=2).save(path)
        media.append(path)

    labels = ", ".join(f"{g.label} ({g.coverage * 100:.0f}%)" for g in garments) or "nothing recognised"
    text = f"garments: {labels}"
    if payload["similarity"] and payload["similarity"]["pairs"]:
        pairs = ", ".join(f"{p['label']} {p['cosine']:.3f}" for p in payload["similarity"]["pairs"])
        text += f"\n  similarity to the second image: {pairs}"
        text += f"\n  outfit cosine (area weighted): {payload['similarity']['outfit_cosine']:.3f}"
    elif payload["similarity"]:
        text += "\n  no garment class appeared in both images, so there is nothing to compare"
    return emit(Result(TASK, payload, media), args.out, args.json, text)


if __name__ == "__main__":
    raise SystemExit(main())
