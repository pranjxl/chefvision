"""Ingredient detection from photos: pick a backend, run it on each image, merge the results."""
from functools import lru_cache

from django.conf import settings

from .base import Detection, DetectionError, DetectionResult, Detector, DetectorUnavailable, merge_frames

__all__ = [
    "Detection", "DetectionError", "DetectionResult", "Detector", "DetectorUnavailable",
    "detect_ingredients", "get_detector", "merge_frames",
]

BACKENDS = ("owlv2", "vlm", "fake")


@lru_cache(maxsize=4)
def _build(backend: str, owl_model: str, vlm_model: str) -> Detector:
    # Imports are lazy so that a missing optional dependency only breaks the backend that needs it.
    if backend == "owlv2":
        from .owlv2 import OwlV2Detector
        return OwlV2Detector(owl_model)
    if backend == "vlm":
        from .vlm import ClaudeVisionDetector
        return ClaudeVisionDetector(vlm_model)
    if backend == "fake":
        from .fake import FakeDetector
        return FakeDetector()
    raise DetectorUnavailable(f"Unknown DETECTOR_BACKEND {backend!r}. Use one of: {', '.join(BACKENDS)}.")


def get_detector(backend: str | None = None) -> Detector:
    """Return the configured detector (cached, so the model loads once per process)."""
    return _build(backend or settings.DETECTOR_BACKEND, settings.OWLV2_MODEL, settings.VLM_MODEL)


def detect_ingredients(images, *, backend: str | None = None, threshold: float | None = None) -> DetectionResult:
    """Detect ingredients in one or more PIL images of the same scene and merge the findings."""
    detector = get_detector(backend)
    merged = merge_frames([detector.detect(image) for image in images])
    cutoff = detector.threshold if threshold is None else threshold
    return DetectionResult(
        items=[d for d in merged if d.score >= cutoff],
        backend=detector.name,
        likely_threshold=detector.likely_threshold,
        images=len(images),
    )
