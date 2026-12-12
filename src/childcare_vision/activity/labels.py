"""Map the 400 Kinetics labels the shipped model was trained on onto childcare activities.

The model speaks Kinetics. A nursery needs a handful of words. The mapping below is
a fixed, hand-written list: a Kinetics class that is not listed here still appears in
the raw top-k output, it simply does not contribute to a group score.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping

GROUPS = ["playing", "learning", "eating", "resting", "care"]

_EXPLICIT: Dict[str, str] = {
    # playing and moving about
    "jumping rope": "playing",
    "hopscotch": "playing",
    "swinging on something": "playing",
    "climbing tree": "playing",
    "climbing ladder": "playing",
    "cartwheeling": "playing",
    "doing aerobics": "playing",
    "breakdancing": "playing",
    "dancing ballet": "playing",
    "dancing charleston": "playing",
    "dancing gangnam style": "playing",
    "dancing macarena": "playing",
    "dribbling basketball": "playing",
    "bouncing on trampoline": "playing",
    "riding a bike": "playing",
    "riding mountain bike": "playing",
    "riding scooter": "playing",
    "roller skating": "playing",
    "skateboarding": "playing",
    "swimming": "playing",
    "running": "playing",
    "jogging": "playing",
    "high kick": "playing",
    "wrestling": "playing",
    "tai chi": "playing",
    # quiet, table work
    "reading book": "learning",
    "writing": "learning",
    "typing": "learning",
    "drawing": "learning",
    "painting": "learning",
    "spray painting": "learning",
    "playing chess": "learning",
    "playing cards": "learning",
    "assembling computer": "learning",
    "making jewelry": "learning",
    "making pottery": "learning",
    "making sushi": "learning",
    "playing recorder": "learning",
    "playing piano": "learning",
    "playing guitar": "learning",
    "playing violin": "learning",
    "singing": "learning",
    # eating and drinking
    "tasting food": "eating",
    "cooking": "eating",
    "baking cookies": "eating",
    "making pizza": "eating",
    # resting
    "sleeping": "resting",
    "resting": "resting",
    "yawning": "resting",
    "sitting": "resting",
    # being looked after
    "hugging": "care",
    "kissing": "care",
    "carrying a baby": "care",
    "holding a baby": "care",
    "feeding a baby": "care",
    "changing a diaper": "care",
    "massaging back": "care",
    "massaging legs": "care",
    "brushing hair": "care",
    "brushing teeth": "care",
    "washing hands": "care",
    "dressing a child": "care",
}

_PREFIX: Dict[str, str] = {
    "playing ": "playing",
    "eating ": "eating",
    "drinking ": "eating",
}


def group_for(label: str) -> str | None:
    """The activity group a Kinetics label belongs to, or None."""
    key = label.strip().lower()
    if key in _EXPLICIT:
        return _EXPLICIT[key]
    for prefix, group in _PREFIX.items():
        if key.startswith(prefix):
            return group
    return None


def group_scores(top: Iterable[Mapping[str, object]]) -> Dict[str, float]:
    """Sum the probabilities of the labels that fall into each group."""
    scores = {group: 0.0 for group in GROUPS}
    for item in top:
        group = group_for(str(item["label"]))
        if group:
            scores[group] += float(item["prob"])
    return {k: round(v, 4) for k, v in scores.items()}


def best_group(scores: Mapping[str, float]) -> str:
    ranked: List[tuple[str, float]] = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return ranked[0][0] if ranked and ranked[0][1] > 0 else "unclear"
