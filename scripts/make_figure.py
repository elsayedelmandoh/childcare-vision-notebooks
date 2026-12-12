"""Compose the README figure out of the runs in docs/results/.

Every panel is an output image the pipelines wrote during the demo run, cropped to its
content and captioned with the number that run produced. Nothing is drawn by hand:

    python scripts/make_figure.py
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
TARGET = ROOT / "docs" / "figures" / "fig-results.png"

CELL_W, CELL_H = 760, 470
CAPTION_H = 74
PAD = 26
INK = (24, 24, 27)
MUTED = (90, 90, 96)


def trim(image: Image.Image) -> Image.Image:
    """Drop the white margin a contact sheet leaves around a single panel."""
    gray = image.convert("L")
    box = gray.point(lambda v: 0 if v > 246 else 255).getbbox()
    return image.crop(box) if box else image


def load(result_dir: str, image_name: str = "result") -> tuple[Image.Image, dict]:
    payload = json.loads((RESULTS / result_dir / f"{result_dir.split('_')[0]}.json").read_text())
    candidates = sorted((RESULTS / result_dir).glob("*.png"))
    return trim(Image.open(candidates[0]).convert("RGB")), payload


def caption_for(name: str, payload: dict) -> tuple[str, str]:
    if name == "detection":
        counts = payload["counts"]
        return ("Kids and caregivers", f"kids {counts.get('kids', 0)}, caregiver "
                                      f"{counts.get('caregiver', 0)} in one frame")
    if name == "activity":
        top = payload["top"][0]
        return ("Activity", f"{payload['activity']}  ({top['label']} {top['prob']:.2f}, "
                            f"8 s clip)")
    if name == "emotion":
        top = max(payload["faces"], key=lambda face: face["confidence"])
        return ("Facial expression", f"{top['expression']} {top['confidence']:.2f} "
                                     f"for the detected face")
    if name == "clothing":
        labels = ", ".join(f"{g['label']} {g['coverage'] * 100:.0f}%" for g in payload["garments"][:2])
        return ("Clothing segmentation", labels)
    return (name, "")


def main() -> int:
    panels = [("detection", "Kids and caregivers"), ("activity", "Activity"),
              ("emotion", "Facial expression"), ("clothing", "Clothing segmentation")]
    cells = []
    for folder, _ in panels:
        image, payload = load(folder)
        title, line = caption_for(folder, payload)
        cells.append((image, title, line))

    width = CELL_W * 2 + PAD * 3
    height = (CELL_H + CAPTION_H) * 2 + PAD * 3 + 54
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=26)
    caption_font = ImageFont.load_default(size=19)
    line_font = ImageFont.load_default(size=18)
    draw.text((PAD, 18), "Four tasks, run on the sample media in samples/", fill=INK, font=title_font)

    for index, (image, title, line) in enumerate(cells):
        row, column = divmod(index, 2)
        x = PAD + column * (CELL_W + PAD)
        y = 54 + PAD + row * (CELL_H + CAPTION_H + PAD)
        scaled = image.copy()
        scaled.thumbnail((CELL_W, CELL_H), Image.LANCZOS)
        canvas.paste(scaled, (x + (CELL_W - scaled.width) // 2, y + (CELL_H - scaled.height) // 2))
        draw.text((x, y + CELL_H + 6), title, fill=INK, font=caption_font)
        draw.text((x, y + CELL_H + 32), line, fill=MUTED, font=line_font)

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(TARGET, optimize=True)
    print(f"wrote {TARGET.relative_to(ROOT)} ({canvas.width}x{canvas.height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
