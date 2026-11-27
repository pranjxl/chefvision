"""Draw N stored recipes with the image backend and measure how well each picture matches its recipe (CLIP)."""
import random
import time
from pathlib import Path

from django.core.management.base import BaseCommand

from core.imaging import _free_llm_memory, build_image_prompt, get_image_backend
from core.imaging.alignment import ClipScorer, alignment_report
from core.models import Recipe


class Command(BaseCommand):
    help = "Benchmark dish-image quality: CLIP image-text alignment, top-1 match accuracy and speed."

    def add_arguments(self, parser):
        parser.add_argument("--n", type=int, default=12)
        parser.add_argument("--seed", type=int, default=7)
        parser.add_argument("--markdown", default="")
        parser.add_argument("--sheet", default="", help="save a contact sheet of the pictures (a .jpg path)")

    def handle(self, *args, **opts):
        rng = random.Random(opts["seed"])
        pks = list(Recipe.objects.filter(source=Recipe.Source.STORED).values_list("pk", flat=True))
        if len(pks) < 2:
            self.stderr.write("Need stored recipes. Run import_recipes first.")
            return
        recipes = list(Recipe.objects.filter(pk__in=rng.sample(pks, min(opts["n"], len(pks)))))
        _free_llm_memory()   # same as the worker: make room on the GPU before loading the image model
        backend = get_image_backend()
        images, captions, times = [], [], []
        for recipe in recipes:
            names = list(recipe.ingredients.values_list("name", flat=True))
            started = time.monotonic()
            images.append(backend.generate(build_image_prompt(recipe.name, names), rng.randrange(2**31)).convert("RGB"))
            times.append(time.monotonic() - started)
            captions.append(f"a photo of {recipe.name}")
            self.stdout.write(f"  drew {recipe.name} ({times[-1]:.1f}s)")
        report = alignment_report(ClipScorer().matrix(images, captions))
        lines = [
            f"Image benchmark: {report['n']} stored recipes, backend '{backend.name}', CLIP ViT-B/32 alignment.", "",
            "| Metric | Value |", "|---|---|",
            f"| Matching picture-caption similarity (mean) | {report['matched']:.3f} |",
            f"| Mismatched picture-caption similarity (mean) | {report['mismatched']:.3f} |",
            f"| Gap | {report['gap']:+.3f} |",
            f"| Top-1 caption match | {report['top1']:.0%} (chance {report['chance']:.0%}) |",
            f"| Seconds per image (mean) | {sum(times) / len(times):.1f} |",
        ]
        out = "\n".join(lines)
        self.stdout.write(out)
        if opts["markdown"]:
            Path(opts["markdown"]).write_text(out + "\n", encoding="utf-8")
        if opts["sheet"]:
            self._sheet(images, [r.name for r in recipes], opts["sheet"])

    def _sheet(self, images, labels, path):
        from PIL import Image, ImageDraw
        cols = min(4, len(images))
        rows = -(-len(images) // cols)
        cell = 256
        sheet = Image.new("RGB", (cols * cell, rows * (cell + 20)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (img, label) in enumerate(zip(images, labels)):
            x, y = (i % cols) * cell, (i // cols) * (cell + 20)
            sheet.paste(img.resize((cell, cell)), (x, y))
            draw.text((x + 4, y + cell + 4), label[:38], fill="black")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path, quality=88)
