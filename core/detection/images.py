"""Safe loading of user-supplied images.

Uploads are untrusted: check size, count, real format and decoded pixel count before anything else
touches them. Photos are processed in memory and never written to disk.
"""
import io

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGES = 8
MAX_BYTES = 10 * 1024 * 1024       # per image
MAX_PIXELS = 50_000_000            # decoded size; guards against decompression bombs
MAX_SIDE = 1280                    # downscale target; detectors resize further themselves
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


class ImageError(ValueError):
    """The upload is unusable. The message is written for the end user."""


def open_image(data: bytes, name: str = "image") -> Image.Image:
    """Decode bytes into an upright RGB image no larger than MAX_SIDE."""
    if len(data) > MAX_BYTES:
        raise ImageError(f"{name} is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in ALLOWED_FORMATS:
            raise ImageError(f"{name} must be a JPEG, PNG or WebP image.")
        if img.width * img.height > MAX_PIXELS:
            raise ImageError(f"{name} has too many pixels. Please use a smaller photo.")
        img.load()
    except ImageError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise ImageError(f"{name} isn't a readable JPEG, PNG or WebP image.") from exc

    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        rgba = img.convert("RGBA")
        flat = Image.new("RGB", rgba.size, "white")  # transparent pixels become white, not black
        flat.paste(rgba, mask=rgba.split()[-1])
        img = flat
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def load_uploads(files) -> list[Image.Image]:
    """Validate and decode a list of Django UploadedFile objects."""
    files = list(files)
    if not files:
        raise ImageError("Please add at least one photo.")
    if len(files) > MAX_IMAGES:
        raise ImageError(f"Please use at most {MAX_IMAGES} photos at a time.")
    images = []
    for f in files:
        if getattr(f, "size", 0) > MAX_BYTES:
            raise ImageError(f"{f.name} is larger than {MAX_BYTES // (1024 * 1024)} MB.")
        images.append(open_image(f.read(MAX_BYTES + 1), name=getattr(f, "name", "image")))
    return images
