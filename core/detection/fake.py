"""A canned detector for developing the UI and for tests without any model or API key.

Select it with DETECTOR_BACKEND=fake. It ignores the image and returns the same ingredients, which
include both confident and doubtful ones so the review step can be exercised.
"""
from .base import Detection, Detector

DEFAULT_DETECTIONS = (
    ("tomato", 0.86), ("onion", 0.74), ("chicken breast", 0.58), ("garlic", 0.27), ("bell pepper", 0.19),
)


class FakeDetector(Detector):
    name = "fake"
    threshold = 0.15
    likely_threshold = 0.30
    floor = 0.0

    def __init__(self, detections=DEFAULT_DETECTIONS):
        self._detections = tuple(detections)

    def detect(self, image) -> list[Detection]:
        return [Detection(name=name, score=score, label=name) for name, score in self._detections]
