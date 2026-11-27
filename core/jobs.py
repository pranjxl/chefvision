"""A small job queue in the database, so the GPU can be anywhere.

The web app creates a Job row and shows its state. In "inline" mode (local development) it runs the job
immediately in the same process. In "remote" mode a separate worker (`manage.py run_worker`) claims rows
with SELECT ... FOR UPDATE SKIP LOCKED, so any number of workers can run without double-processing.
Free hosts have no GPU: the worker can run on a laptop or a free Colab/Kaggle notebook, pointed at the same database.
"""
import base64
import hashlib
import logging
import threading
from dataclasses import asdict
from datetime import timedelta

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from .models import Job, Recipe, WorkerStatus

logger = logging.getLogger(__name__)

HOUR = timedelta(hours=1)
KEEP_JOBS = timedelta(hours=24)


class JobRefused(Exception):
    """The job was not created. The message is written for the visitor; `http` is the response status."""
    http = 503


class RateLimited(JobRefused):
    http = 429


class WorkerOffline(JobRefused):
    http = 503


# ---- who is asking, and how much

def client_key(request) -> str:
    """A salted hash of the caller's address. Used only to rate-limit; the address itself is never stored."""
    ip = request.META.get("REMOTE_ADDR", "")
    if getattr(settings, "TRUST_PROXY_HEADERS", False):
        forwarded = request.META.get("HTTP_X_FORWARDED_FOR", "")
        ip = forwarded.split(",")[0].strip() or ip
    return hashlib.sha256(f"{settings.SECRET_KEY}|{ip}".encode()).hexdigest()[:32]


def check_limits(client: str) -> None:
    now = timezone.now()
    if client and Job.objects.filter(client=client, created_at__gte=now - HOUR).count() >= settings.JOB_LIMIT_PER_HOUR:
        raise RateLimited(f"You've used your {settings.JOB_LIMIT_PER_HOUR} AI requests for this hour. "
                          "Browsing and ingredient search still work, and you can try again later.")
    if Job.objects.filter(status=Job.Status.QUEUED).count() >= settings.JOB_QUEUE_MAX:
        raise RateLimited("The kitchen is busy right now. Please try again in a few minutes.")


# ---- worker presence

def worker_online(kind: str | None = None) -> bool:
    """True when running inline (this process is the worker) or a worker has checked in recently."""
    if settings.JOB_MODE == "inline":
        return True
    fresh = WorkerStatus.objects.filter(last_seen__gte=timezone.now() - timedelta(seconds=settings.WORKER_ONLINE_SECONDS))
    return any(kind is None or kind in w.kinds.split(",") for w in fresh)


def heartbeat(name: str, kinds: list[str], jobs_done: int | None = None) -> None:
    fields = {"kinds": ",".join(kinds), "last_seen": timezone.now()}
    if jobs_done is not None:
        fields["jobs_done"] = jobs_done
    WorkerStatus.objects.update_or_create(name=name, defaults=fields)


# ---- creating and claiming jobs

def create_job(kind: str, payload: dict | None = None, client: str = "") -> Job:
    """Create a job without limit checks (used for follow-up work such as drawing a recipe we just wrote)."""
    job = Job.objects.create(kind=kind, payload=payload or {}, client=client)
    if settings.JOB_MODE == "inline":
        run_job(job)
    return job


def submit(kind: str, payload: dict, client: str = "") -> Job:
    """Create a job on behalf of a visitor, after checking that it can be served."""
    Job.objects.filter(created_at__lt=timezone.now() - KEEP_JOBS).delete()
    check_limits(client)
    if not worker_online(kind):
        raise WorkerOffline("The AI kitchen is offline right now, so this feature is paused. "
                            "Recipe browsing and typed ingredient search still work.")
    return create_job(kind, payload, client)


def claim_next(worker: str, kinds: list[str]) -> Job | None:
    with transaction.atomic():
        job = (Job.objects.select_for_update(skip_locked=True)
               .filter(status=Job.Status.QUEUED, kind__in=kinds).order_by("created_at").first())
        if job is None:
            return None
        job.status, job.worker, job.started_at = Job.Status.RUNNING, worker, timezone.now()
        job.save(update_fields=["status", "worker", "started_at"])
        return job


def expire_stale(job: Job) -> Job:
    """A job nobody picked up (or that a crashed worker abandoned) must not spin forever."""
    now = timezone.now()
    limit = timedelta(seconds=settings.JOB_STALE_SECONDS)
    queued_too_long = job.status == Job.Status.QUEUED and now - job.created_at > limit
    running_too_long = job.status == Job.Status.RUNNING and job.started_at and now - job.started_at > 2 * limit
    if queued_too_long or running_too_long:
        _finish(job, Job.Status.FAILED, error="The AI kitchen didn't respond in time. Please try again.",
                result={"title": "That took too long", "http": 503})
    return job


# ---- running jobs

def _finish(job: Job, status: str, *, result: dict | None = None, error: str = "") -> None:
    job.status, job.error, job.finished_at = status, error[:200], timezone.now()
    job.result = result or {}
    job.payload = {}     # photos and pantry text are not kept once the work is over
    job.save(update_fields=["status", "error", "finished_at", "result", "payload"])


def _fail(job: Job, title: str, message: str, http: int = 503) -> None:
    _finish(job, Job.Status.FAILED, error=message, result={"title": title, "http": http})


def _run_detect(job: Job) -> dict:
    from .detection import detect_ingredients
    from .detection.images import open_image

    images = [open_image(base64.b64decode(b64), name=f"photo {i}") for i, b64 in enumerate(job.payload["images"], 1)]
    result = detect_ingredients(images)
    return {"items": [asdict(d) for d in result.items], "backend": result.backend,
            "likely_threshold": result.likely_threshold, "images": result.images}


def _run_recipe(job: Job) -> dict:
    from .generation import generate_recipe
    from .imaging import enqueue_image

    p = job.payload
    made = generate_recipe(
        p["ingredients"], diet=p.get("diet", ""), max_minutes=p.get("max_minutes"),
        high_protein=p.get("high_protein", False), snack=p.get("snack", False), staples=p.get("staples", True),
    )
    enqueue_image(made.recipe)
    return {"recipe_id": made.recipe.pk, "have": made.have, "missing": made.missing,
            "attempts": made.attempts, "seconds": round(made.seconds, 1)}


def _run_image(job: Job) -> dict:
    from .imaging import make_image
    return {"status": make_image(job.payload["recipe_id"])}


HANDLERS = {Job.Kind.DETECT: _run_detect, Job.Kind.RECIPE: _run_recipe, Job.Kind.IMAGE: _run_image}


def run_job(job: Job) -> Job:
    """Do the work for one job and record the outcome. Never raises: a bad job must not stop a worker."""
    from .detection import DetectionError, DetectorUnavailable
    from .detection.images import ImageError
    from .generation import GenerationError, GenerationUnavailable

    if job.status == Job.Status.QUEUED:
        job.status, job.started_at = Job.Status.RUNNING, timezone.now()
        job.save(update_fields=["status", "started_at"])
    try:
        _finish(job, Job.Status.DONE, result=HANDLERS[job.kind](job))
    except ImageError as exc:
        _fail(job, "We couldn't use those photos", str(exc), 422)
    except DetectorUnavailable as exc:
        logger.warning("Ingredient detector unavailable: %s", exc)
        _fail(job, "Photo detection isn't available right now", str(exc))
    except DetectionError as exc:
        logger.warning("Ingredient detection failed: %s", exc)
        _fail(job, "Something went wrong while looking at your photos", str(exc))
    except GenerationUnavailable as exc:
        logger.warning("Recipe generator unavailable: %s", exc)
        _fail(job, "Recipe writing isn't available right now", str(exc))
    except GenerationError as exc:
        logger.warning("Recipe generation failed: %s", exc)
        _fail(job, "We couldn't write that recipe", str(exc))
    except Exception:  # noqa: BLE001 - one bad job must never take the worker down
        logger.exception("Job %s (%s) crashed", job.pk, job.kind)
        _fail(job, "Something went wrong", "An unexpected error stopped this request. Please try again.")
    return job


# ---- the worker loop

class Heartbeat(threading.Thread):
    """Keeps the worker marked online during long jobs (loading a model can take over a minute)."""

    def __init__(self, name: str, kinds: list[str], every: float = 15.0):
        super().__init__(daemon=True)
        self.worker_name, self.kinds, self.every, self._stop_event = name, kinds, every, threading.Event()

    def run(self):
        from django.db import connection
        try:
            while not self._stop_event.wait(self.every):
                try:
                    heartbeat(self.worker_name, self.kinds)
                except Exception:  # noqa: BLE001
                    logger.warning("Heartbeat failed", exc_info=True)
        finally:
            connection.close()

    def stop(self):
        self._stop_event.set()
