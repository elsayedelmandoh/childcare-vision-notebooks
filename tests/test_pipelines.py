"""Fast checks on the parts that do not need a model, plus one run of each pipeline."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from childcare_vision.activity.labels import best_group, group_for, group_scores
from childcare_vision.clothing.model import cosine, extract_garments
from childcare_vision.common import contact_sheet, draw_boxes, fit, is_clip, sample_frames
from childcare_vision.emotion.model import Tracker, iou, window_summary


def test_activity_groups():
    assert group_for("playing kickball") == "playing"
    assert group_for("eating cake") == "eating"
    assert group_for("reading book") == "learning"
    assert group_for("something nobody mapped") is None
    scores = group_scores([{"label": "playing cricket", "prob": 0.8},
                           {"label": "archery", "prob": 0.2}])
    assert scores["playing"] == 0.8
    assert best_group(scores) == "playing"


def test_iou_and_tracking():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [50, 50, 10, 10]) == 0.0
    tracker = Tracker()
    assert tracker.update([(0, 0, 10, 10)]) == [1]
    assert tracker.update([(1, 1, 10, 10)]) == [1]
    assert tracker.update([(200, 200, 10, 10)]) == [2]


def test_window_summary():
    faces = [{"time": 0.0, "confidence": 0.9, "states": {"happy": 0.9, "neutral": 0.1, "sad": 0.0}},
             {"time": 1.0, "confidence": 0.8, "states": {"happy": 0.7, "neutral": 0.3, "sad": 0.0}}]
    windows = window_summary(faces, 30)
    assert len(windows) == 1
    assert windows[0]["state"] == "happy"
    assert windows[0]["faces"] == 2


def test_cosine_and_garments():
    a = np.array([1.0, 0.0])
    assert cosine(a, a) == pytest.approx(1.0)
    assert cosine(a, np.array([0.0, 1.0])) == pytest.approx(0.0)
    labels = np.zeros((10, 10), dtype=int)
    labels[2:6, 2:8] = 4  # upper clothes
    garments = extract_garments(Image.new("RGB", (10, 10), (10, 20, 30)), labels, min_coverage=0.01)
    assert [g.label for g in garments] == ["Upper-clothes"]
    assert garments[0].box == [2, 2, 7, 5]


def test_drawing_and_clips(tmp_path):
    image = Image.new("RGB", (200, 120), (250, 250, 250))
    marked = draw_boxes(image, [{"box": [10, 10, 60, 60], "label": "kids 0.9"}])
    assert marked.size == image.size
    assert fit(Image.new("RGB", (400, 200)), 100).size == (100, 50)
    assert contact_sheet([("a", image), ("b", image)]).width == 1040
    assert is_clip("x.mp4") and not is_clip("x.jpg")
    clip = tmp_path / "tiny.mp4"
    import cv2
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for _ in range(20):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    assert len(sample_frames(clip, fps=5, max_frames=4)) == 4


@pytest.mark.slow
def test_detection_runs():
    from childcare_vision.detection.predict import detect_frame
    from childcare_vision.detection.model import load
    image = Image.open("samples/images/nursery_playroom.jpg")
    found = detect_frame(load(), image, 0.25)
    assert found and all(item["class"] in {"kids", "caregiver"} for item in found)
