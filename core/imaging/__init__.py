"""Dish images for AI-generated recipes: a local diffusion model run by a Celery worker."""
import io
import logging
import random
import time
from functools import lru_cache

from django.conf import settings
from django.core.files.base import ContentFile
from django.utils import timezone

from core.models import Recipe

from .base import ImageBackend, ImageUnavailable
from .fake import FakeImageBackend
from .prompt import build_image_prompt
from .sdxl_turbo import SDXLTurboBackend

__all__ = ["BACKENDS", "ImageUnavailable", "build_image_prompt", "enqueue_image", "get_image_backend", "make_image"]

logger = logging.getLogger(__name__)
BACKENDS = ("sdxl-turbo", "fake")


@lru_cache(maxsize=4)
def _build(name: str) -> ImageBackend:
    if name == "sdxl-turbo":
        return SDXLTurboBackend()   # cached, so the model is loaded into the GPU once per worker
    if name == "fake":
        return FakeImageBackend()
    raise ImageUnavailable(f"Unknown IMAGE_BACKEND {name!r}. Use one of: {', '.join(BACKENDS)}.")


def get_image_backend(name: str | None = None) -> ImageBackend:
    return _build(name or settings.IMAGE_BACKEND)


def _free_llm_memory() -> None:
    """Ask Ollama to drop its model from VRAM so the diffusion model has room. Best effort."""
    if settings.LLM_BACKEND != "ollama" or settings.IMAGE_BACKEND == "fake":
        return
    try:
        from core.generation.ollama import OllamaBackend
        OllamaBackend().unload()
    except Exception:  # noqa: BLE001
        logger.info("Could not unload the language model before image generation.", exc_info=True)


def _set_state(pk: int, **fields) -> None:
    Recipe.objects.filter(pk=pk).update(**fields)


def make_image(recipe_id: int) -> str:
    """Generate and store the image for one pending AI recipe. Returns the final status."""
    recipe = Recipe.objects.filter(pk=recipe_id, source=Recipe.Source.GENERATED).first()
    if recipe is None or recipe.image_status != Recipe.ImageStatus.PENDING:
        return "skipped"
    names = list(recipe.recipe_ingredients.select_related("ingredient").values_list("ingredient__name", flat=True))
    prompt = build_image_prompt(recipe.name, names)
    seed = random.randrange(2**31)
    started = time.monotonic()
    try:
        backend = get_image_backend()
        _free_llm_memory()
        image = backend.generate(prompt, seed)
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, "JPEG", quality=90)
    except ImageUnavailable as exc:
        logger.warning("Image generation unavailable: %s", exc)
        _set_state(recipe_id, image_status=Recipe.ImageStatus.FAILED, image_error=str(exc)[:200])
        return "failed"
    except Exception:  # noqa: BLE001 - a broken image must never take the worker down
        logger.exception("Image generation failed for recipe %s", recipe_id)
        _set_state(recipe_id, image_status=Recipe.ImageStatus.FAILED, image_error="Something went wrong while drawing the dish.")
        return "failed"

    old = recipe.image.name
    recipe.image.save(f"recipe-{recipe.pk}-{seed}.jpg", ContentFile(buffer.getvalue()), save=False)
    recipe.image_status = Recipe.ImageStatus.READY
    recipe.image_prompt, recipe.image_seed, recipe.image_error = prompt, seed, ""
    recipe.image_seconds = time.monotonic() - started
    recipe.save(update_fields=["image", "image_status", "image_prompt", "image_seed", "image_seconds", "image_error"])
    if old and old != recipe.image.name:
        recipe.image.storage.delete(old)
    return "ready"


def enqueue_image(recipe: Recipe) -> Recipe:
    """Mark the recipe's image as pending and hand the work to Celery. Never raises."""
    from core.tasks import generate_dish_image

    recipe.image_status = Recipe.ImageStatus.PENDING
    recipe.image_requested_at = timezone.now()
    recipe.image_error = ""
    recipe.save(update_fields=["image_status", "image_requested_at", "image_error"])
    try:
        generate_dish_image.delay(recipe.pk)
    except Exception:  # noqa: BLE001 - e.g. Redis is down
        logger.warning("Could not queue image generation.", exc_info=True)
        _set_state(recipe.pk, image_status=Recipe.ImageStatus.FAILED,
                   image_error="The image worker could not be reached. Start Redis and the Celery worker.")
    recipe.refresh_from_db()
    return recipe
