"""The GPU worker: claims queued jobs (read photos, write recipes, draw dishes) and runs them.

Run it anywhere that has the GPU and can reach the same database as the web app:
    python manage.py run_worker
On a free Kaggle or Colab GPU, see deploy/kaggle_worker.ipynb and deploy/colab_worker.ipynb.
--idle-exit and --max-hours make the worker switch itself off, so a free GPU quota is not wasted.
"""
import os
import signal
import socket
import time

from django.core.management.base import BaseCommand, CommandError

from core import jobs
from core.models import Job, WorkerStatus


class Command(BaseCommand):
    help = "Run a GPU worker that processes jobs from the database queue."

    def add_arguments(self, parser):
        parser.add_argument("--name", default=f"{socket.gethostname()}-{os.getpid()}")
        parser.add_argument("--kinds", default="detect,recipe,image", help="comma-separated: detect, recipe, image")
        parser.add_argument("--poll", type=float, default=2.0, help="seconds to wait when the queue is empty")
        parser.add_argument("--idle-exit", type=float, default=0.0, metavar="MINUTES",
                            help="exit after this many minutes with no jobs (0 = never); saves free GPU hours")
        parser.add_argument("--max-hours", type=float, default=0.0,
                            help="exit cleanly after this many hours (0 = never), before a free session is cut off")
        parser.add_argument("--once", action="store_true", help="process one job (if any) and exit; for testing")

    def handle(self, *args, **opts):
        kinds = [k.strip() for k in opts["kinds"].split(",") if k.strip()]
        unknown = set(kinds) - {k.value for k in Job.Kind}
        if unknown or not kinds:
            raise CommandError(f"Unknown job kinds: {', '.join(sorted(unknown)) or '(none)'}")
        name, done = opts["name"], 0
        started_at = last_job_at = time.monotonic()
        stopping = False

        def stop(*_):
            nonlocal stopping
            stopping = True
        signal.signal(signal.SIGINT, stop)
        try:
            signal.signal(signal.SIGTERM, stop)
        except (ValueError, AttributeError):   # not available in every environment
            pass

        jobs.heartbeat(name, kinds, 0)
        beat = jobs.Heartbeat(name, kinds)
        beat.start()
        self.stdout.write(f"Worker {name!r} is online for: {', '.join(kinds)}. Press Ctrl+C to stop.")
        try:
            while not stopping:
                job = jobs.claim_next(name, kinds)
                if job is None:
                    if opts["once"]:
                        break
                    now = time.monotonic()
                    if opts["idle_exit"] and now - last_job_at >= opts["idle_exit"] * 60:
                        self.stdout.write(f"No jobs for {opts['idle_exit']:g} min, switching off to save GPU time.")
                        break
                    if opts["max_hours"] and now - started_at >= opts["max_hours"] * 3600:
                        self.stdout.write(f"Reached {opts['max_hours']:g} h, switching off.")
                        break
                    time.sleep(opts["poll"])
                    continue
                started = time.monotonic()
                jobs.run_job(job)
                done += 1
                last_job_at = time.monotonic()
                jobs.heartbeat(name, kinds, done)
                self.stdout.write(f"  {job.kind} {job.pk} -> {job.status} ({time.monotonic() - started:.1f}s)")
                if opts["once"]:
                    break
        finally:
            beat.stop()
            WorkerStatus.objects.filter(name=name).delete()    # go offline immediately, not after the timeout
            self.stdout.write("Worker stopped.")
