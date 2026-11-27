import base64
import io
import logging
from types import SimpleNamespace

from django.conf import settings
from django.core.paginator import Paginator
from django.db import connection
from django.db.models import Case, IntegerField, Q, Value, When
from django.http import Http404, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_POST
from django.views.decorators.vary import vary_on_headers
from rest_framework import serializers
from rest_framework.decorators import api_view
from rest_framework.response import Response

from . import jobs
from .detection import Detection, DetectionResult
from .detection.images import MAX_IMAGES, ImageError, load_uploads
from .filters import apply_recipe_filters
from .forms import CookForm, RecipeFilterForm
from .imaging import enqueue_image
from .models import Job, Recipe
from .retrieval import rank_recipes

logger = logging.getLogger(__name__)

PAGE_SIZE = 12
MAX_DETECTED = 40
COOK_LIMITS = (4, 8, 12)   # "about four" recommendations by default, with a "show more" step


def home(request):
    stored = Recipe.objects.filter(source=Recipe.Source.STORED)
    featured = list(stored.defer("embedding").order_by("?")[:6])
    created = list(Recipe.objects.filter(source=Recipe.Source.GENERATED, image_status=Recipe.ImageStatus.READY, image_data__isnull=False)
                   .defer("image_data", "embedding").order_by("-created_at")[:3])
    return render(request, "home.html", {"recipe_count": stored.count(), "featured": featured, "created": created})


def filter_recipes(params):
    """Apply the discovery-page filters to the stored-recipe collection."""
    form = RecipeFilterForm(params)
    qs = Recipe.objects.filter(source=Recipe.Source.STORED)
    if not form.is_valid():
        return form, qs.order_by("name")

    data = form.cleaned_data
    q = data["q"].strip()
    if q:
        for term in q.split()[:6]:
            qs = qs.filter(Q(name__icontains=term) | Q(ingredients__name__icontains=term))
        qs = qs.distinct()
    qs = apply_recipe_filters(
        qs, diet=data["diet"], high_protein=data["high_protein"], snack=data["snack"], max_minutes=data["max_minutes"],
    )

    sort = data["sort"] or "best"
    if sort == "quickest":
        qs = qs.order_by("minutes", "name")
    elif sort == "protein":
        qs = qs.order_by("-protein_g", "name")
    elif sort == "calories":
        qs = qs.order_by("calories", "name")
    elif sort == "name" or not q:
        qs = qs.order_by("name")
    else:  # "best" with a search term: recipes whose *name* matches come first
        qs = qs.annotate(
            name_hit=Case(When(name__icontains=q.split()[0], then=Value(1)), default=Value(0), output_field=IntegerField())
        ).order_by("-name_hit", "name")
    return form, qs


@vary_on_headers("HX-Request")
def recipe_list(request):
    form, qs = filter_recipes(request.GET)
    page = Paginator(qs, PAGE_SIZE).get_page(request.GET.get("page"))
    params = request.GET.copy()
    params.pop("page", None)
    context = {"form": form, "page": page, "querystring": params.urlencode(), "total": page.paginator.count}
    htmx = request.htmx and not request.htmx.history_restore_request
    return render(request, "recipes/_results.html" if htmx else "recipes/list.html", context)


def recipe_detail(request, pk):
    recipe = get_object_or_404(Recipe.objects.defer("image_data"), pk=pk)
    return render(request, "recipes/detail.html", {"recipe": recipe})


def _use_htmx_partial(request) -> bool:
    return bool(request.htmx) and not request.htmx.history_restore_request


def _privacy_note() -> str:
    if settings.JOB_MODE == "remote":
        return "Photos are sent to our GPU worker, read once and deleted straight away. They are never kept."
    if settings.DETECTOR_BACKEND == "vlm":
        return "Photos are sent to Anthropic's API to identify ingredients. This app does not save them."
    return "Photos are analysed on this computer and are not saved."


def _cook_context(request, **extra):
    context = {"form": CookForm(), "review_form": CookForm(auto_id="rv_%s"), "max_images": MAX_IMAGES,
               "privacy_note": _privacy_note(), "result": None, "searched": False, "review": None, "error": None}
    context.update(extra)
    return context


@vary_on_headers("HX-Request")
def cook(request):
    """'Cook with my ingredients': ranked recipes for typed and/or photo-detected ingredients."""
    searched = bool(request.GET)
    form = CookForm(request.GET or None)
    result, more_query = None, ""
    if searched and form.is_valid():
        data = form.cleaned_data
        detected = [d for d in request.GET.getlist("detected") if d.strip()][:MAX_DETECTED]
        pantry = ", ".join([*detected, data["ingredients"]])
        if pantry.strip(" ,"):
            limit = data["limit"] if data["limit"] in COOK_LIMITS else COOK_LIMITS[0]
            result = rank_recipes(
                pantry, diet=data["diet"], high_protein=data["high_protein"], snack=data["snack"],
                max_minutes=data["max_minutes"], staples=form.assume_staples, limit=limit,
            )
            if result.candidates > len(result.items) and limit < COOK_LIMITS[-1]:
                params = request.GET.copy()
                params["limit"] = COOK_LIMITS[COOK_LIMITS.index(limit) + 1]
                more_query = params.urlencode()
    context = _cook_context(request, form=form, result=result, searched=searched, more_query=more_query)
    return render(request, "cook/_results.html" if _use_htmx_partial(request) else "cook/index.html", context)


def _jpeg_b64(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _refused(request, template, exc, **extra):
    """A job could not be created (offline worker, rate limit). Shown in the slot the result would have filled."""
    title = "Please slow down" if isinstance(exc, jobs.RateLimited) else "The AI kitchen is offline"
    context = _cook_context(request, error=str(exc), error_title=title, **extra)
    return render(request, template, context, status=exc.http)


def _render_job(request, job):
    """The slot for a job: a waiting indicator that polls itself, the finished result, or the error."""
    job = jobs.expire_stale(job)
    if job.status in (Job.Status.QUEUED, Job.Status.RUNNING):
        context = {"job": job, "online": jobs.worker_online(job.kind)}
        if _use_htmx_partial(request):
            return render(request, "cook/_waiting.html", context)
        return render(request, "cook/index.html", _cook_context(request, waiting_job=job, **context))

    template = "cook/_review.html" if job.kind == Job.Kind.DETECT else "cook/_generated.html"
    if job.status == Job.Status.FAILED:
        context = _cook_context(request, error=job.error, error_title=job.result.get("title", "Something went wrong"))
        status = job.result.get("http", 503)
    elif job.kind == Job.Kind.DETECT:
        r = job.result
        review = DetectionResult(items=[Detection(**d) for d in r["items"]], backend=r["backend"],
                                 likely_threshold=r["likely_threshold"], images=r["images"])
        context, status = _cook_context(request, review=review), 200
    else:   # a written recipe
        recipe = get_object_or_404(Recipe.objects.defer("image_data"), pk=job.result["recipe_id"])
        generated = SimpleNamespace(recipe=recipe, have=job.result["have"], missing=job.result["missing"])
        context, status = {"generated": generated}, 200
    if not _use_htmx_partial(request):
        if job.kind == Job.Kind.RECIPE and status == 200:
            return redirect("recipe_detail", pk=job.result["recipe_id"])
        template = "cook/index.html"
    return render(request, template, context, status=status)


@require_POST
def cook_detect(request):
    """Step 1 -> 2: queue ingredient detection for the uploaded photos (or video frames)."""
    try:
        images = load_uploads(request.FILES.getlist("images"))
    except ImageError as exc:
        context = _cook_context(request, error=str(exc), error_title="We couldn't use those photos")
        return render(request, "cook/_review.html" if _use_htmx_partial(request) else "cook/index.html", context, status=422)
    try:
        job = jobs.submit(Job.Kind.DETECT, {"images": [_jpeg_b64(i) for i in images]}, jobs.client_key(request))
    except jobs.JobRefused as exc:
        return _refused(request, "cook/_review.html" if _use_htmx_partial(request) else "cook/index.html", exc)
    return _render_job(request, job)


@require_POST
def cook_generate(request):
    """Queue a new AI recipe built from the pantry; the result appears in place when the worker finishes."""
    form = CookForm(request.POST)
    if not form.is_valid() or not form.cleaned_data["ingredients"].strip(" ,"):
        message = "Add at least one ingredient first." if form.is_valid() else "Those preferences were not valid."
        return render(request, "cook/_generated.html",
                      {"error": message, "error_title": "We couldn't use that request"}, status=422)
    data = form.cleaned_data
    payload = {
        "ingredients": data["ingredients"], "diet": data["diet"], "max_minutes": int(data["max_minutes"] or 0) or None,
        "high_protein": data["high_protein"], "snack": data["snack"], "staples": form.assume_staples,
    }
    try:
        job = jobs.submit(Job.Kind.RECIPE, payload, jobs.client_key(request))
    except jobs.JobRefused as exc:
        title = "Please slow down" if isinstance(exc, jobs.RateLimited) else "The AI kitchen is offline"
        return render(request, "cook/_generated.html", {"error": str(exc), "error_title": title}, status=exc.http)
    return _render_job(request, job)


def job_status(request, pk):
    """Polled by the waiting indicator until the job is done."""
    return _render_job(request, get_object_or_404(Job, pk=pk))


def _generated_recipe_or_404(pk):
    return get_object_or_404(Recipe.objects.defer("image_data"), pk=pk, source=Recipe.Source.GENERATED)


def recipe_image(request, pk):
    """The dish-image slot for an AI recipe. HTMX polls this while the image is being drawn."""
    return render(request, "recipes/_image.html", {"recipe": _generated_recipe_or_404(pk)})


def recipe_image_file(request, pk):
    """The picture itself, served from the database with long caching (the URL changes when it is redrawn)."""
    row = Recipe.objects.filter(pk=pk, source=Recipe.Source.GENERATED).values_list("image_data", "image_seed").first()
    if not row or not row[0]:
        raise Http404("No image")
    response = HttpResponse(bytes(row[0]), content_type="image/jpeg")
    response["Cache-Control"] = "public, max-age=86400"
    response["ETag"] = f'"{pk}-{row[1]}"'
    return response


@require_POST
def recipe_image_retry(request, pk):
    """Draw the dish again (after a failure, a stalled job, or just for a different picture)."""
    recipe = _generated_recipe_or_404(pk)
    if recipe.image_status != Recipe.ImageStatus.PENDING or recipe.image_is_stale:
        try:
            jobs.check_limits(jobs.client_key(request))
            recipe = enqueue_image(recipe)
        except jobs.JobRefused as exc:
            Recipe.objects.filter(pk=pk).update(image_status=Recipe.ImageStatus.FAILED, image_error=str(exc)[:200])
            recipe = _generated_recipe_or_404(pk)
    return render(request, "recipes/_image.html", {"recipe": recipe})


def gallery(request):
    """Recent AI creations: a showcase that also works while the GPU worker is offline."""
    recipes = (Recipe.objects.filter(source=Recipe.Source.GENERATED, image_status=Recipe.ImageStatus.READY, image_data__isnull=False)
               .defer("image_data", "embedding").order_by("-created_at")[:24])
    return render(request, "gallery.html", {"recipes": recipes})


def about(request):
    return render(request, "about.html", {"stored_count": Recipe.objects.filter(source=Recipe.Source.STORED).count()})


class MatchRequestSerializer(serializers.Serializer):
    ingredients = serializers.ListField(child=serializers.CharField(max_length=80), min_length=1, max_length=40)
    diet = serializers.ChoiceField(choices=["veg", "nonveg"], required=False, allow_blank=True, default="")
    high_protein = serializers.BooleanField(default=False)
    snack = serializers.BooleanField(default=False)
    max_minutes = serializers.IntegerField(required=False, allow_null=True, min_value=1, max_value=1000)
    staples = serializers.BooleanField(default=True)
    limit = serializers.IntegerField(default=8, min_value=1, max_value=20)


@api_view(["POST"])
def api_match(request):
    """POST {"ingredients": ["chicken", "tomato"], "diet": "veg", ...} -> ranked recipes."""
    body = MatchRequestSerializer(data=request.data)
    body.is_valid(raise_exception=True)
    d = body.validated_data
    result = rank_recipes(
        d["ingredients"], diet=d["diet"], high_protein=d["high_protein"], snack=d["snack"],
        max_minutes=d.get("max_minutes"), staples=d["staples"], limit=d["limit"],
    )
    return Response({
        "ingredients": result.ingredients,
        "semantic_used": result.semantic_used,
        "candidates": result.candidates,
        "results": [
            {
                "id": item.recipe.pk, "name": item.recipe.name, "diet": item.recipe.diet,
                "minutes": item.recipe.minutes, "url": reverse("recipe_detail", args=[item.recipe.pk]),
                "score": round(item.score, 4), "coverage": round(item.coverage, 4), "usage": round(item.usage, 4),
                "similarity": round(item.similarity, 4), "have": item.have, "missing": item.missing,
                "approx": [{"you_have": u, "recipe_needs": r} for u, r in item.approx],
            }
            for item in result.items
        ],
    })


def _check_database() -> dict:
    try:
        with connection.cursor() as cur:
            cur.execute("SELECT 1")
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            row = cur.fetchone()
        # pgvector is required from Phase 2 onward, so a missing extension is a failure.
        return {"ok": row is not None, "pgvector": row[0] if row else None}
    except Exception as exc:  # noqa: BLE001 - health endpoint reports any failure
        return {"ok": False, "error": str(exc)}


def health(request):
    checks = {"database": _check_database()}
    healthy = all(c["ok"] for c in checks.values())
    checks["ai_worker"] = {"online": jobs.worker_online(), "mode": settings.JOB_MODE}   # informational, never fails the check
    return JsonResponse(
        {"status": "ok" if healthy else "degraded", "checks": checks},
        status=200 if healthy else 503,
    )
