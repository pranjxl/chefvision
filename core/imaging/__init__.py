"""Dish images for AI-generated recipes: a diffusion model run by the GPU worker."""
import io
import logging
import random
import time
from functools import lru_cache

from django.conf import settings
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

    recipe.image_data = buffer.getvalue()
    recipe.image_status = Recipe.ImageStatus.READY
    recipe.image_prompt, recipe.image_seed, recipe.image_error = prompt, seed, ""
    recipe.image_seconds = time.monotonic() - started
    recipe.save(update_fields=["image_data", "image_status", "image_prompt", "image_seed", "image_seconds", "image_error"])
    return "ready"


def enqueue_image(recipe: Recipe) -> Recipe:
    """Mark the recipe's image as pending and queue the drawing. Never raises."""
    from core import jobs

    if settings.JOB_MODE != "inline" and not jobs.worker_online(jobs.Job.Kind.IMAGE):
        _set_state(recipe.pk, image_status=Recipe.ImageStatus.FAILED,
                   image_error="The AI kitchen is offline right now, so no picture was drawn. Try again later.")
        return Recipe.objects.defer("image_data").get(pk=recipe.pk)
    _set_state(recipe.pk, image_status=Recipe.ImageStatus.PENDING, image_requested_at=timezone.now(), image_error="")
    try:
        jobs.create_job(jobs.Job.Kind.IMAGE, {"recipe_id": recipe.pk})
    except Exception:  # noqa: BLE001
        logger.warning("Could not queue image generation.", exc_info=True)
        _set_state(recipe.pk, image_status=Recipe.ImageStatus.FAILED, image_error="The picture could not be queued.")
    return Recipe.objects.defer("image_data").get(pk=recipe.pk)
