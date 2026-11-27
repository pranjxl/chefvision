"""Django settings for ChefVision."""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(int(default))).strip().lower() in {"1", "true", "yes", "on"}


SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "insecure-dev-key-change-me")
DEBUG = env_bool("DJANGO_DEBUG", True)
ALLOWED_HOSTS = [h.strip() for h in os.getenv("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",") if h.strip()]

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
IMAGE_STALE_SECONDS = int(os.getenv("IMAGE_STALE_SECONDS", "600"))  # "pending" longer than this means no worker picked it up
MEDIA_URL = "/media/"

# Celery / Redis
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CELERY_BROKER_URL = REDIS_URL
CELERY_RESULT_BACKEND = REDIS_URL
CELERY_TASK_TRACK_STARTED = True
# Set CELERY_EAGER=1 to run tasks inside the web process (no worker needed; the page waits while the image is made).
CELERY_TASK_ALWAYS_EAGER = os.getenv("CELERY_EAGER", "0") == "1" or "test" in sys.argv
CELERY_TASK_TIME_LIMIT = 60 * 10
