"""Measure ingredient-detection accuracy on your own labelled photos.

Folder layout (default data/eval_photos/):
    photo1.jpg, photo2.png, ...
    labels.json  ->  {"photo1.jpg": ["tomato", "onion"], "photo2.png": ["eggs", "milk", "butter"]}

Run with --init first to create labels.json with an empty entry per photo, then fill it in.
"""
import json
import time
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from core.detection import DetectionError, DetectorUnavailable, get_detector
from core.detection.images import ImageError, open_image
from core.detection.metrics import EMPTY, precision_recall_f1, score_image
from core.detection.vocabulary import VOCABULARY
from core.matching import match_credit, parse_user_ingredients

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
THRESHOLDS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 0.9)


class Command(BaseCommand):
    help = "Precision / recall / F1 of ingredient detection on labelled photos, with a threshold sweep."

    def add_arguments(self, parser):
        parser.add_argument("--dir", default=str(Path(settings.BASE_DIR) / "data" / "eval_photos"))
        parser.add_argument("--backend", nargs="+", default=None, help="One or more of owlv2, vlm, fake (default: DETECTOR_BACKEND).")
        parser.add_argument("--init", action="store_true", help="Create labels.json with an empty entry for every new photo, then stop.")
        parser.add_argument("--markdown", default=None, help="Also write the report to this file.")

    def handle(self, *args, dir, backend, init, markdown, **options):
        folder = Path(dir)
        if not folder.is_dir():
            raise CommandError(f"Folder not found: {folder}. Create it and put your photos in it.")
        photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        labels_path = folder / "labels.json"
        labels = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else {}

        if init:
            added = 0
            for photo in photos:
                if photo.name not in labels:
                    labels[photo.name] = []
                    added += 1
            labels_path.write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
            self.stdout.write(f"Wrote {labels_path} ({added} new photos to label, {len(photos)} total). Fill in each list, then run again.")
            return

        truth = {p: parse_user_ingredients(labels.get(p.name, [])) for p in photos}
        photos = [p for p in photos if truth[p]]
        if not photos:
            raise CommandError("No labelled photos. Run with --init, then fill in labels.json.")

        out_of_vocab = sum(1 for p in photos for t in truth[p] if not any(match_credit(v.name, t) > 0 for v in VOCABULARY))
        n_truth = sum(len(truth[p]) for p in photos)
        lines = [
            f"Detection benchmark: {len(photos)} labelled photos, {n_truth} labelled ingredients.",
            f"{out_of_vocab} of {n_truth} labelled ingredients ({out_of_vocab / n_truth:.0%}) are outside the detector vocabulary "
            f"(this caps recall for the vocabulary-based backend).",
        ]
        images = {}
        for p in photos:
            try:
                images[p] = open_image(p.read_bytes(), name=p.name)
            except ImageError as exc:
                raise CommandError(str(exc)) from exc

        for name in backend or [settings.DETECTOR_BACKEND]:
            try:
                detector = get_detector(name)
            except DetectorUnavailable as exc:
                raise CommandError(f"{name}: {exc}") from exc
            raw, started = {}, time.perf_counter()
            for p in photos:
                try:
                    raw[p] = detector.detect(images[p])
                except DetectionError as exc:
                    raise CommandError(f"{name} on {p.name}: {exc}") from exc
            per_image = (time.perf_counter() - started) / len(photos)
            lines += ["", f"### Backend: {detector.name} ({per_image:.2f} s/photo, default threshold {detector.threshold})", "",
                      "| threshold | precision | recall | F1 | ingredients shown per photo |", "|---|---|---|---|---|"]
            thresholds = sorted(set(THRESHOLDS) | {detector.threshold})
            for t in thresholds:
                total = EMPTY
                shown = 0
                for p in photos:
                    names = [d.name for d in raw[p] if d.score >= t]
                    shown += len(names)
                    total += score_image(names, truth[p])
                precision, recall, f1 = precision_recall_f1(total)
                mark = "**" if t == detector.threshold else ""
                lines.append(f"| {mark}{t:g}{mark} | {precision:.3f} | {recall:.3f} | {f1:.3f} | {shown / len(photos):.1f} |")
        lines += ["", "Matching is lenient in the same way as recipe matching: 'chicken' counts as correct for 'chicken breast'.",
                  "Bold row = the threshold the app uses. Choose it by balancing precision (fewer wrong suggestions) and recall (fewer misses)."]
        report = "\n".join(lines)
        self.stdout.write(report)
        if markdown:
            Path(markdown).write_text(report + "\n", encoding="utf-8")
