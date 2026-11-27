#!/bin/sh
# Container entrypoint: apply migrations, then serve with gunicorn. One process with threads keeps memory low.
set -e
python manage.py migrate --noinput
exec gunicorn config.wsgi:application \
  --bind "0.0.0.0:${PORT:-8000}" --workers "${WEB_CONCURRENCY:-1}" --threads 4 --timeout 60 \
  --access-logfile -
