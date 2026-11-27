"""Shared types for ingredient detectors (no heavy imports here)."""
from dataclasses import dataclass


class DetectorUnavailable(RuntimeError):
    """The backend can't be used at all: package missing, model can't load, no API key."""


class DetectionError(RuntimeError):
    """The backend is available but failed on this input (network error, malformed reply, ...)."""


@dataclass(frozen=True)
class Detection:
    name: str          # normalized ingredient name, comparable with recipe ingredients
    score: float       # 0..1; meaning is backend-specific, compare it with that backend's thresholds
    label: str = ""    # what the model called it, kept for debugging
    frames: int = 1    # in how many of the submitted photos/frames it was seen


@dataclass
class DetectionResult:
    items: list[Detection]
    backend: str
    likely_threshold: float
    images: int

    @property
    def likely(self) -> list[Detection]:
        return [d for d in self.items if d.score >= self.likely_threshold]

    @property
    def maybe(self) -> list[Detection]:
        return [d for d in self.items if d.score < self.likely_threshold]

    @property
    def names(self) -> list[str]:
        return [d.name for d in self.items]


class Detector:
    """Base class. Subclasses implement detect() for ONE image (a PIL.Image in RGB mode).

    detect() returns every candidate at or above `floor`; the pipeline applies `threshold`. Keeping the
    low-scoring candidates lets evaluate_detection sweep thresholds without re-running the model.
    """

    name = "base"
    threshold = 0.0          # minimum score to show the user
    likely_threshold = 0.5   # at or above: pre-ticked in the review step
    floor = 0.0              # lowest score detect() returns

    def detect(self, image) -> list[Detection]:  # pragma: no cover - interface
        raise NotImplementedError


def merge_frames(per_frame: list[list[Detection]]) -> list[Detection]:
    """Combine detections from several photos or video frames of the same scene.

    Within a frame the best score per ingredient wins; across frames we keep the best score and count
    in how many frames the ingredient appeared. Ordered by score, then by how often it was seen.
    """
    best: dict[str, Detection] = {}
    seen: dict[str, int] = {}
    for frame in per_frame:
        in_frame: dict[str, Detection] = {}
        for d in frame:
            if d.name not in in_frame or d.score > in_frame[d.name].score:
                in_frame[d.name] = d
        for name, d in in_frame.items():
            seen[name] = seen.get(name, 0) + 1
            if name not in best or d.score > best[name].score:
                best[name] = d
    merged = [Detection(name=d.name, score=d.score, label=d.label, frames=seen[d.name]) for d in best.values()]
    merged.sort(key=lambda d: (-d.score, -d.frames, d.name))
    return merged
