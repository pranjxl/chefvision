"""Recipe generation: ask a language model for a recipe built from the user's ingredients, then verify it."""
import logging
import time
from dataclasses import dataclass
from functools import lru_cache

from django.conf import settings
from django.db import transaction

from core.embeddings import get_embedder, recipe_embedding_text
from core.matching import parse_user_ingredients
from core.models import Ingredient, Recipe, RecipeIngredient

from .base import Draft, GenerationError, GenerationUnavailable, InvalidRecipe, LLMBackend
from .fake import FakeBackend
from .ollama import OllamaBackend
from .prompt import SYSTEM, build_user_prompt
from .validate import validate_recipe

__all__ = ["BACKENDS", "GeneratedRecipe", "GenerationError", "GenerationUnavailable", "generate_draft",
           "generate_recipe", "get_backend", "save_draft"]

logger = logging.getLogger(__name__)
BACKENDS = ("ollama", "fake")
ATTEMPTS = 2   # one retry, with the validation error shown to the model


@dataclass
class GeneratedRecipe:
    recipe: Recipe
    have: list[str]
    missing: list[str]
    attempts: int
    seconds: float


@lru_cache(maxsize=4)
def _build(name: str) -> LLMBackend:
    if name == "ollama":
        return OllamaBackend()
    if name == "fake":
        return FakeBackend()
    raise GenerationUnavailable(f"Unknown LLM_BACKEND {name!r}. Use one of: {', '.join(BACKENDS)}.")


def get_backend(name: str | None = None) -> LLMBackend:
    return _build(name or settings.LLM_BACKEND)


def generate_draft(pantry, *, diet="", max_minutes=None, high_protein=False, snack=False, staples=True,
                   backend: LLMBackend | None = None) -> tuple[Draft, int]:
    """Ask the model, validate, and retry once with feedback. Returns (draft, attempts used)."""
    user = parse_user_ingredients(pantry)
    if not user:
        raise GenerationError("Add at least one ingredient first.")
    backend = backend or get_backend()
    feedback = ""
    for attempt in range(1, ATTEMPTS + 1):
        prompt = build_user_prompt(user, diet=diet, max_minutes=max_minutes, high_protein=high_protein,
                                   snack=snack, feedback=feedback)
        text = backend.complete(SYSTEM, prompt)
        try:
            return validate_recipe(text, user, diet=diet, max_minutes=max_minutes, staples=staples), attempt
        except InvalidRecipe as exc:
            logger.info("Generated recipe rejected (attempt %d): %s", attempt, exc)
            feedback = str(exc)
    raise GenerationError(f"The model could not write a usable recipe ({feedback}) Please try again.")


def _embedding_for(draft: Draft):
    try:
        return get_embedder().embed([recipe_embedding_text(draft.name, [n for n, _ in draft.ingredients], ["ai-generated"])])[0]
    except Exception:  # noqa: BLE001 - the vector is optional; a recipe is useful without it
        logger.warning("Could not embed generated recipe.", exc_info=True)
        return None


@transaction.atomic
def save_draft(draft: Draft) -> Recipe:
    recipe = Recipe.objects.create(
        source=Recipe.Source.GENERATED, source_id=None, name=draft.name, description=draft.description,
        minutes=draft.minutes, ingredients_raw=draft.lines, steps=draft.steps, tags=["ai-generated"],
        diet=draft.diet, embedding=_embedding_for(draft),
    )
    for position, (name, quantity) in enumerate(draft.ingredients):
        ingredient, _ = Ingredient.objects.get_or_create(name=name)
        RecipeIngredient.objects.create(recipe=recipe, ingredient=ingredient, position=position, quantity=quantity)
    return recipe


def generate_recipe(pantry, **options) -> GeneratedRecipe:
    started = time.monotonic()
    draft, attempts = generate_draft(pantry, **options)
    recipe = save_draft(draft)
    return GeneratedRecipe(recipe=recipe, have=draft.have, missing=draft.missing, attempts=attempts,
                           seconds=time.monotonic() - started)
