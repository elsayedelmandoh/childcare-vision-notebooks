"""Run all four tasks on the sample media and write the outputs the figure is built from.

    python scripts/run_demo.py
    python scripts/make_figure.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from childcare_vision.activity.predict import main as activity  # noqa: E402
from childcare_vision.clothing.predict import main as clothing  # noqa: E402
from childcare_vision.detection.predict import main as detect  # noqa: E402
from childcare_vision.emotion.predict import main as emotion  # noqa: E402

RESULTS = ROOT / "docs" / "results"

JOBS = [
    ("detection", detect, ["--image", "samples/images/nursery_playroom.jpg"]),
    ("detection_classroom", detect, ["--image", "samples/images/classroom_blocks.jpg"]),
    ("activity", activity, ["--clip", "samples/clips/children_playing.mp4"]),
    ("emotion", emotion, ["--image", "samples/images/smiling_woman.jpg"]),
    ("emotion_crying", emotion, ["--image", "samples/images/crying_girl.jpg"]),
    ("clothing", clothing, ["--image", "samples/images/uzbek_dress.jpg"]),
    ("clothing_compare", clothing, ["--image", "samples/images/uzbek_dress.jpg",
                                    "--compare", "samples/images/dress_dover.jpg"]),
]


def main() -> int:
    import os
    os.chdir(ROOT)
    for name, entry, args in JOBS:
        print(f"\n=== {name}")
        entry([*args, "--out", str(RESULTS / name)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
