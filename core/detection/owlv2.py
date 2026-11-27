"""Local open-vocabulary detection with OWLv2 (Google, via Hugging Face transformers).

OWLv2 scores ~3,600 image patches against free-text prompts such as "a photo of a tomato". We ask
about every ingredient in core.detection.vocabulary, let each patch vote for its single best-matching
ingredient (so one object doesn't fire several similar labels), and keep the best score per ingredient.

Runs on the local GPU when available. Photos never leave the machine.
"""
import logging
import threading

from django.conf import settings

from .base import Detection, DetectionError, Detector, DetectorUnavailable
from .vocabulary import VOCABULARY, VocabItem

logger = logging.getLogger(__name__)


def best_per_label(
    scores: list[float], label_index: list[int], vocabulary: tuple[VocabItem, ...] = VOCABULARY, floor: float = 0.0,
) -> list[Detection]:
    """Reduce per-patch results to one Detection per ingredient.

    scores[i] / label_index[i] are the top score and the index of its best prompt for patch i. Patches
    below `floor` are ignored. Pure function, so it can be tested without a model.
    """
    best: dict[int, float] = {}
    for score, idx in zip(scores, label_index):
        if score >= floor and score > best.get(idx, -1.0):
            best[idx] = score
    found = [
        Detection(name=vocabulary[idx].name, score=round(float(score), 4), label=vocabulary[idx].noun)
        for idx, score in best.items()
    ]
    found.sort(key=lambda d: (-d.score, d.name))
    return found


class OwlV2Detector(Detector):
    name = "owlv2"

    def __init__(self, model_name: str | None = None, vocabulary: tuple[VocabItem, ...] = VOCABULARY, device: str | None = None):
        try:
            import torch
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
        except ImportError as exc:
            raise DetectorUnavailable(
                "Photo detection needs PyTorch and transformers. Run: pip install -r requirements-ml.txt"
            ) from exc

        self._torch = torch
        self.model_name = model_name or settings.OWLV2_MODEL
        self.vocabulary = vocabulary
        self.threshold = settings.DETECTION_THRESHOLD
        self.likely_threshold = settings.DETECTION_LIKELY
        self.floor = min(0.05, self.threshold)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()  # one forward pass at a time; the dev server is multi-threaded
        self._queries = [item.prompt for item in vocabulary]

        logger.info("Loading %s on %s", self.model_name, self.device)
        try:
            self._processor = Owlv2Processor.from_pretrained(self.model_name)
            self._model = Owlv2ForObjectDetection.from_pretrained(self.model_name).to(self.device).eval()
        except Exception as exc:
            raise DetectorUnavailable(f"Could not load the detection model {self.model_name!r}: {exc}") from exc

    def detect(self, image) -> list[Detection]:
        torch = self._torch
        try:
            with self._lock, torch.inference_mode():
                inputs = self._processor(text=[self._queries], images=image, return_tensors="pt").to(self.device)
                logits = self._model(**inputs).logits[0]          # (patches, prompts)
                scores, label_index = torch.sigmoid(logits).max(dim=-1)
        except Exception as exc:
            raise DetectionError(f"The detection model failed on this image: {exc}") from exc
        return best_per_label(scores.tolist(), label_index.tolist(), self.vocabulary, self.floor)
