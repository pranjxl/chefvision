"""Hybrid recipe retrieval: ingredient overlap + semantic similarity (pgvector) + hard filters."""
import logging
from dataclasses import dataclass

from django.conf import settings
from django.db.models import Prefetch
from pgvector.django import CosineDistance

from .embeddings import EmbedderUnavailable, get_embedder, query_text
from .filters import apply_recipe_filters
from .matching import Weights, hybrid_score, match_credit, parse_user_ingredients, score_overlap
from .models import Ingredient, Recipe, RecipeIngredient

logger = logging.getLogger(__name__)


@dataclass
class RankedRecipe:
    recipe: Recipe
    score: float
    coverage: float
    usage: float
    similarity: float
    have: list[str]
    missing: list[str]
    approx: tuple[tuple[str, str], ...] = ()

    @property
    def coverage_pct(self) -> int:
        return round(self.coverage * 100)

    @property
    def considered(self) -> int:
        return len(self.have) + len(self.missing)


@dataclass
class RankResult:
    items: list[RankedRecipe]
    semantic_used: bool
    candidates: int
    ingredients: list[str]


def default_weights() -> Weights:
    return Weights(**settings.RANKING_WEIGHTS)


def _matching_ingredient_ids(user: list[str]) -> list[int]:
    return [
        pk for pk, name in Ingredient.objects.values_list("id", "name")
        if any(match_credit(u, name) > 0 for u in user)
    ]


def rank_recipes(
    ingredients,
    *,
    diet="",
    high_protein=False,
    snack=False,
    max_minutes=None,
    staples=True,
    limit: int | None = 8,
    weights: Weights | None = None,
    candidates: str = "matching",
    embedder=None,
    source: str = Recipe.Source.STORED,
) -> RankResult:
    """Rank recipes for a pantry.

    candidates="matching": only recipes sharing at least one ingredient (the normal mode).
    candidates="all": every recipe passing the filters (used for the semantic-only baseline).
    If the embedding backend is unavailable the ranking degrades to overlap-only instead of failing.
    """
    user = parse_user_ingredients(ingredients)
    weights = weights or default_weights()
    if not user:
        return RankResult([], False, 0, [])

    qs = apply_recipe_filters(
        Recipe.objects.filter(source=source),
        diet=diet, high_protein=high_protein, snack=snack, max_minutes=max_minutes,
    )
    if candidates == "matching":
        ids = _matching_ingredient_ids(user)
        if not ids:
            return RankResult([], False, 0, user)
        qs = qs.filter(pk__in=RecipeIngredient.objects.filter(ingredient_id__in=ids).values("recipe_id"))

    # Lean pipeline: scoring only needs ingredient names and one distance per candidate, so fetch exactly
    # that with plain queries (no model objects, no 384-number vectors) and build full Recipe objects only
    # for the few results we return. This is about 4x faster than loading every candidate as a model.
    semantic_used = False
    distances: dict[int, float] = {}
    if weights.similarity > 0 or candidates == "all":
        try:
            embedder = embedder or get_embedder()
            vector = embedder.embed([query_text(user)])[0]
            distances = dict(
                qs.exclude(embedding__isnull=True).annotate(distance=CosineDistance("embedding", vector))
                .values_list("pk", "distance")
            )
            semantic_used = True
        except EmbedderUnavailable:
            if candidates == "all":
                raise
            logger.warning("Embedding backend unavailable; ranking by ingredient overlap only.", exc_info=True)

    ingredient_names: dict[int, list[str]] = {}
    rows = (
        RecipeIngredient.objects.filter(recipe_id__in=qs.values("pk"))
        .order_by("recipe_id", "position").values_list("recipe_id", "ingredient__name")
    )
    for recipe_id, name in rows:
        ingredient_names.setdefault(recipe_id, []).append(name)

    scored = []
    for recipe_id, names in ingredient_names.items():
        overlap = score_overlap(user, names, staples=staples)
        distance = distances.get(recipe_id)
        similarity = 1.0 - float(distance) if distance is not None else 0.0
        score = hybrid_score(
            overlap.coverage, overlap.usage, similarity, len(overlap.missing), weights, considered=overlap.considered,
        )
        scored.append((recipe_id, score, similarity, overlap))
    # Tie-break on name needs only a light query; full Recipe objects are built for the winners alone.
    names_by_id = dict(Recipe.objects.filter(pk__in=[t[0] for t in scored]).values_list("pk", "name"))
    scored.sort(key=lambda t: (-t[1], names_by_id[t[0]]))
    top = scored if limit is None else scored[:limit]
    recipes = Recipe.objects.defer("embedding").in_bulk([t[0] for t in top])
    items = [
        RankedRecipe(
            recipe=recipes[rid], score=score, coverage=o.coverage, usage=o.usage, similarity=sim,
            have=o.have, missing=o.missing, approx=o.approx,
        )
        for rid, score, sim, o in top
    ]
    return RankResult(items=items, semantic_used=semantic_used, candidates=len(scored), ingredients=user)
