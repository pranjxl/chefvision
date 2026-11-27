import time
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from core.detection import DetectionError, DetectorUnavailable, get_detector, merge_frames
from core.detection.images import ImageError, open_image


class Command(BaseCommand):
    help = "Run ingredient detection on one or more image files and print what was found (a smoke test)."

    def add_arguments(self, parser):
        parser.add_argument("images", nargs="+", help="Paths to JPEG / PNG / WebP photos.")
        parser.add_argument("--backend", default=None, help="owlv2, vlm or fake (default: DETECTOR_BACKEND).")
        parser.add_argument("--all", action="store_true", help="Also show candidates below the display threshold.")

    def handle(self, *args, images, backend, all, **options):
        try:
            detector = get_detector(backend)
        except DetectorUnavailable as exc:
            raise CommandError(str(exc)) from exc
        device = getattr(detector, "device", "-")
        self.stdout.write(f"backend={detector.name} device={device} show>={detector.threshold} pre-tick>={detector.likely_threshold}")

        per_image = []
        for path in images:
            try:
                image = open_image(Path(path).read_bytes(), name=Path(path).name)
            except (OSError, ImageError) as exc:
                raise CommandError(f"{path}: {exc}") from exc
            started = time.perf_counter()
            try:
                per_image.append(detector.detect(image))
            except DetectionError as exc:
                raise CommandError(str(exc)) from exc
            self.stdout.write(f"  {Path(path).name}: {time.perf_counter() - started:.2f}s")

        merged = merge_frames(per_image)
        shown = merged if all else [d for d in merged if d.score >= detector.threshold]
        self.stdout.write("")
        self.stdout.write(f"{'ingredient':<24}{'score':>7}  {'seen in':>8}  level")
        for d in shown:
            level = "likely" if d.score >= detector.likely_threshold else ("maybe" if d.score >= detector.threshold else "below threshold")
            self.stdout.write(f"{d.name:<24}{d.score:>7.3f}  {d.frames:>3}/{len(per_image):<4}  {level}")
        if not shown:
            self.stdout.write("(nothing found)")
