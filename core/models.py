import uuid

from django.conf import settings
from django.db import models
from django.utils import timezone
from pgvector.django import HnswIndex, VectorField

# Tags from the Food.com dataset that describe timing/bookkeeping rather than the dish.
_NOISY_TAGS = {
    "time-to-make", "course", "preparation", "main-ingredient", "cuisine", "occasion",
    "dietary", "equipment", "taste-mood", "number-of-servings", "main-dish", "easy",
    "healthy", "low-in-something", "North-American", "north-american",
}


class Ingredient(models.Model):
    """A normalized (lowercase, singularized) ingredient name used for matching."""

    name = models.CharField(max_length=120, unique=True)

    class Meta:
        ordering = ["name"]

    def __str__(self):
        return self.name


class Recipe(models.Model):
    class Source(models.TextChoices):
        STORED = "stored", "Stored"
        GENERATED = "generated", "AI-generated"

    class Diet(models.TextChoices):
        VEG = "veg", "Vegetarian"
        EGG = "egg", "Contains egg"
        NONVEG = "nonveg", "Non-vegetarian"

    # stored = imported from the dataset, generated = created by the LLM in Phase 4
    source = models.CharField(max_length=10, choices=Source.choices, default=Source.STORED, db_index=True)
    # Original dataset id, so re-imports are idempotent. Null for generated recipes.
    source_id = models.IntegerField(null=True, blank=True, unique=True)

    name = models.CharField(max_length=255)
    description = models.TextField(blank=True)
    minutes = models.PositiveIntegerField(default=0)

    # Display copy of the ingredient lines, as written in the source.
    ingredients_raw = models.JSONField(default=list)
    steps = models.JSONField(default=list)
    tags = models.JSONField(default=list)
    # Raw Food.com vector: [calories, fat %DV, sugar %DV, sodium %DV, protein %DV, sat fat %DV, carbs %DV]
    nutrition = models.JSONField(default=list)

    # Derived at import time so filtering and sorting stay plain indexed SQL.
    diet = models.CharField(max_length=6, choices=Diet.choices, default=Diet.VEG, db_index=True)
    calories = models.FloatField(null=True, blank=True)
    protein_g = models.FloatField(null=True, blank=True, db_index=True)
    is_high_protein = models.BooleanField(default=False, db_index=True)
    is_snack = models.BooleanField(default=False, db_index=True)

    # Normalized ingredients for matching (Phases 2-4).
    ingredients = models.ManyToManyField(Ingredient, through="RecipeIngredient", related_name="recipes")

    # Filled in Phase 2 (all-MiniLM-L6-v2 produces 384 dimensions).
    embedding = VectorField(dimensions=384, null=True, blank=True)

    # Dish image (Phase 5): only AI-generated recipes get one, made by a local diffusion model.
    class ImageStatus(models.TextChoices):
        NONE = "none", "Not requested"
        PENDING = "pending", "Generating"
        READY = "ready", "Ready"
        FAILED = "failed", "Failed"

    # JPEG bytes live in the database, not on disk: free hosts have temporary disks, and the GPU worker that
    # draws the picture may run on a different machine from the web server.
    image_data = models.BinaryField(null=True, blank=True, editable=False)
    image_status = models.CharField(max_length=7, choices=ImageStatus.choices, default=ImageStatus.NONE)
    image_prompt = models.TextField(blank=True)
    image_seed = models.BigIntegerField(null=True, blank=True)
    image_seconds = models.FloatField(null=True, blank=True)
    image_requested_at = models.DateTimeField(null=True, blank=True)
    image_error = models.CharField(max_length=200, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["name"]
        indexes = [
            # Approximate nearest-neighbour index for cosine similarity search (Phase 2).
            HnswIndex(
                name="recipe_embedding_hnsw", fields=["embedding"], m=16, ef_construction=64,
                opclasses=["vector_cosine_ops"],
            ),
        ]

    def __str__(self):
        return self.name

    @property
    def display_tags(self):
        return [
            t for t in self.tags
            if t not in _NOISY_TAGS and not t.endswith("-or-less") and not t[:1].isdigit()
        ][:6]

    @property
    def image_is_stale(self) -> bool:
        """Pending for far too long: the worker is probably not running."""
        if self.image_status != self.ImageStatus.PENDING or not self.image_requested_at:
            return False
        return (timezone.now() - self.image_requested_at).total_seconds() > settings.IMAGE_STALE_SECONDS

    @property
    def is_veg(self):
        return self.diet == self.Diet.VEG

    @property
    def nutrition_facts(self):
        """Human-readable nutrition panel, or an empty dict if the data is missing."""
        if len(self.nutrition) != 7:
            return {}
        calories, fat, sugar, sodium, protein, sat_fat, carbs = self.nutrition
        return {
            "Calories": f"{calories:.0f} kcal",
            "Protein": f"{protein * 0.5:.0f} g ({protein:.0f}% DV)",
            "Total fat": f"{fat:.0f}% DV",
            "Saturated fat": f"{sat_fat:.0f}% DV",
            "Carbohydrates": f"{carbs:.0f}% DV",
            "Sugar": f"{sugar:.0f}% DV",
            "Sodium": f"{sodium:.0f}% DV",
        }


class RecipeIngredient(models.Model):
    recipe = models.ForeignKey(Recipe, on_delete=models.CASCADE, related_name="recipe_ingredients")
    ingredient = models.ForeignKey(Ingredient, on_delete=models.CASCADE, related_name="recipe_ingredients")
    position = models.PositiveSmallIntegerField(default=0)
    # Empty for stored recipes (the dataset has no quantities); LLM-generated recipes fill this.
    quantity = models.CharField(max_length=60, blank=True)

    class Meta:
        ordering = ["recipe_id", "position"]
        constraints = [
            models.UniqueConstraint(fields=["recipe", "ingredient"], name="unique_ingredient_per_recipe"),
        ]

    def __str__(self):
        return f"{self.recipe_id}: {self.ingredient_id}"


class Job(models.Model):
    """A piece of GPU work for the worker: read photos, write a recipe, or draw a dish.

    The web app only creates rows and shows their state. A worker (on a laptop, or a free Colab or Kaggle GPU)
    claims them with SELECT ... FOR UPDATE SKIP LOCKED, so several workers can run without double-processing.
    """

    class Kind(models.TextChoices):
        DETECT = "detect", "Read photos"
        RECIPE = "recipe", "Write recipe"
        IMAGE = "image", "Draw dish"

    class Status(models.TextChoices):
        QUEUED = "queued", "Queued"
        RUNNING = "running", "Running"
        DONE = "done", "Done"
        FAILED = "failed", "Failed"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    kind = models.CharField(max_length=8, choices=Kind.choices)
    status = models.CharField(max_length=8, choices=Status.choices, default=Status.QUEUED)
    payload = models.JSONField(default=dict)    # inputs; photos are removed as soon as the job finishes
    result = models.JSONField(default=dict)
    error = models.CharField(max_length=200, blank=True)
    client = models.CharField(max_length=32, blank=True, db_index=True)   # salted hash of the caller, for rate limits
    worker = models.CharField(max_length=60, blank=True)
    created_at = models.DateTimeField(default=timezone.now)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["created_at"]
        indexes = [models.Index(fields=["status", "created_at"], name="job_status_created_idx")]

    def __str__(self):
        return f"{self.kind} {self.status} {self.id}"


class WorkerStatus(models.Model):
    """Heartbeat from a running worker, so the site can say whether AI features are available right now."""

    name = models.CharField(max_length=60, unique=True)
    kinds = models.CharField(max_length=60)
    last_seen = models.DateTimeField(default=timezone.now)
    jobs_done = models.PositiveIntegerField(default=0)

    def __str__(self):
        return self.name
