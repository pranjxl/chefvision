"""Placeholder pictures for UI work and tests: no GPU and no model download needed."""
import random

from .base import ImageBackend


class FakeImageBackend(ImageBackend):
    name = "fake"

    def generate(self, prompt: str, seed: int):
        from PIL import Image, ImageDraw
        rng = random.Random(seed)
        size = 512
        base = tuple(rng.randrange(150, 230) for _ in range(3))
        image = Image.new("RGB", (size, size), base)
        draw = ImageDraw.Draw(image)
        draw.ellipse((56, 56, size - 56, size - 56), fill=(250, 250, 248), outline=(200, 195, 185), width=6)
        draw.ellipse((120, 120, size - 120, size - 120), fill=tuple(rng.randrange(120, 200) for _ in range(3)))
        draw.text((24, size - 28), prompt.split(",")[0][:60], fill=(60, 60, 60))
        return image
