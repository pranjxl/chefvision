# Web app image for a free CPU host (Render, Koyeb, Fly...). The GPU work runs in a separate worker: see docs/DEPLOY.md.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PRODUCTION=1 JOB_MODE=remote EMBEDDER_BACKEND=fastembed FASTEMBED_CACHE_PATH=/app/.fastembed

WORKDIR /app
COPY requirements.txt requirements-deploy.txt ./
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY . .
# Bake the embedding model into the image so the first search is not slow. Not fatal if the build has no network.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2')" \
    || echo "Embedding model will be downloaded on first use."
RUN DJANGO_SECRET_KEY=build-time-only-secret-key-not-used-at-runtime-0123456789 python manage.py collectstatic --noinput

RUN useradd --create-home app && chown -R app:app /app
USER app

EXPOSE 8000
CMD ["sh", "start.sh"]
