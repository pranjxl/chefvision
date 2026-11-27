"""Django settings for ChefVision."""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(int(default))).strip().lower() in {"1", "true", "yes", "on"}


# PRODUCTION=1 turns on the strict settings used on a public server (see docs/DEPLOY.md).
PRODUCTION = env_bool("PRODUCTION", False)
SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "insecure-dev-key-change-me")
DEBUG = False if PRODUCTION else env_bool("DJANGO_DEBUG", True)
ALLOWED_HOSTS = [h.strip() for h in os.getenv("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",") if h.strip()]
CSRF_TRUSTED_ORIGINS = [o.strip() for o in os.getenv("DJANGO_CSRF_TRUSTED_ORIGINS", "").split(",") if o.strip()]

if PRODUCTION and (SECRET_KEY.startswith("insecure") or len(SECRET_KEY) < 32):
    from django.core.exceptions import ImproperlyConfigured
    raise ImproperlyConfigured("Set DJANGO_SECRET_KEY to a random string of at least 32 characters when PRODUCTION=1.")

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "django.contrib.postgres",
    "rest_framework",
    "django_htmx",
    "core",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "core.middleware.SecurityHeadersMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "django_htmx.middleware.HtmxMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
                "core.context.site",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"
ASGI_APPLICATION = "config.asgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": os.getenv("POSTGRES_DB", "chefvision"),
        "USER": os.getenv("POSTGRES_USER", "chefvision"),
        "PASSWORD": os.getenv("POSTGRES_PASSWORD", "chefvision"),
        "HOST": os.getenv("POSTGRES_HOST", "localhost"),
        "PORT": os.getenv("POSTGRES_PORT", "5432"),
    }
}
# One connection string (Neon, Supabase, Render ...) replaces the separate POSTGRES_* settings.
if os.getenv("DATABASE_URL"):
    import dj_database_url
    DATABASES["default"] = dj_database_url.parse(os.environ["DATABASE_URL"], conn_max_age=60, conn_health_checks=True)

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATICFILES_DIRS = [BASE_DIR / "static"] if (BASE_DIR / "static").exists() else []
STATIC_ROOT = BASE_DIR / "staticfiles"
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {"BACKEND": "whitenoise.storage.CompressedManifestStaticFilesStorage" if PRODUCTION
                    else "django.contrib.staticfiles.storage.StaticFilesStorage"},
}

MEDIA_ROOT = BASE_DIR / "media"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

REST_FRAMEWORK = {
    "DEFAULT_RENDERER_CLASSES": ["rest_framework.renderers.JSONRenderer"],
    "DEFAULT_PARSER_CLASSES": [
        "rest_framework.parsers.JSONParser",
        "rest_framework.parsers.MultiPartParser",
    ],
}

# Embeddings and ranking (Phase 2)
# "sentence-transformers" for real semantic vectors; "hash" is an offline stand-in for tests/smoke runs.
EMBEDDER_BACKEND = os.getenv("EMBEDDER_BACKEND", "sentence-transformers")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RANKING_WEIGHTS = {"coverage": 0.45, "usage": 0.20, "similarity": 0.20, "missing": 0.15, "prior": 1.0}

# Ingredient detection from photos (Phase 3)
# "owlv2" = local open-vocabulary detector (default, photos stay on this machine);
# "vlm" = hosted Claude vision (needs ANTHROPIC_API_KEY); "fake" = canned results for UI work and tests.
DETECTOR_BACKEND = os.getenv("DETECTOR_BACKEND", "owlv2")
OWLV2_MODEL = os.getenv("OWLV2_MODEL", "google/owlv2-base-patch16-ensemble")
DETECTION_THRESHOLD = float(os.getenv("DETECTION_THRESHOLD", "0.25"))  # show at or above this score
DETECTION_LIKELY = float(os.getenv("DETECTION_LIKELY", "0.30"))        # pre-tick at or above this score
VLM_MODEL = os.getenv("VLM_MODEL", "claude-sonnet-5-5")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# Recipe generation (Phase 4)
# "ollama" = local LLM served by Ollama (free, offline); "fake" = deterministic recipes for UI work and tests.
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "180"))  # seconds; the first call also loads the model into VRAM

# Dish image generation (Phase 5)
# "sdxl-turbo" = local diffusion model on the GPU; "fake" = placeholder pictures for UI work and tests.
IMAGE_BACKEND = os.getenv("IMAGE_BACKEND", "sdxl-turbo")
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "stabilityai/sdxl-turbo")
IMAGE_STEPS = int(os.getenv("IMAGE_STEPS", "4"))        # SDXL-Turbo is distilled for 1-4 steps
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "512"))
IMAGE_OFFLOAD = os.getenv("IMAGE_OFFLOAD", "auto")      # auto | none | model | sequential (see core/imaging/sdxl_turbo.py)
IMAGE_STALE_SECONDS = int(os.getenv("IMAGE_STALE_SECONDS", "300"))  # "pending" longer than this means no worker picked it up
MEDIA_URL = "/media/"

# Jobs (photo reading, recipe writing, dish drawing)
# "inline": the web process does the work itself while the request waits (local development, one command).
# "remote": the web app only queues jobs and a separate GPU worker (`manage.py run_worker`) does them.
JOB_MODE = os.getenv("JOB_MODE", "inline")
JOB_LIMIT_PER_HOUR = int(os.getenv("JOB_LIMIT_PER_HOUR", "12"))     # per visitor
JOB_QUEUE_MAX = int(os.getenv("JOB_QUEUE_MAX", "30"))               # waiting jobs across all visitors
JOB_STALE_SECONDS = int(os.getenv("JOB_STALE_SECONDS", "300"))      # queued this long: nobody is working
GITHUB_URL = os.getenv("GITHUB_URL", "")   # shown in the footer when set
WORKER_ONLINE_SECONDS = int(os.getenv("WORKER_ONLINE_SECONDS", "60"))

# Public-server hardening (only when PRODUCTION=1; local development runs over plain http)
TRUST_PROXY_HEADERS = env_bool("TRUST_PROXY_HEADERS", PRODUCTION)   # rate limits need the visitor's real address
if PRODUCTION:
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
    SECURE_SSL_REDIRECT = True
    SECURE_REDIRECT_EXEMPT = [r"^health/$"]      # health checks come over plain http from the host's own network
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True
    SECURE_HSTS_SECONDS = int(os.getenv("SECURE_HSTS_SECONDS", "3600"))   # raise to a year once you are sure
    SECURE_CONTENT_TYPE_NOSNIFF = True
    SECURE_REFERRER_POLICY = "same-origin"
    X_FRAME_OPTIONS = "DENY"

LOGGING = {
    "version": 1, "disable_existing_loggers": False,
    "formatters": {"plain": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}},
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "plain"}},
    "root": {"handlers": ["console"], "level": os.getenv("LOG_LEVEL", "INFO")},
}
