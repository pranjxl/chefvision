import io
from datetime import timedelta
from unittest import mock

from django.core.management import call_command
from django.test import RequestFactory, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone
from PIL import Image

from . import jobs
from .models import Job, Recipe, WorkerStatus


def png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 40, 30)).save(buf, "PNG")
    return buf.getvalue()


def upload(name="a.png"):
    from django.core.files.uploadedfile import SimpleUploadedFile
    return SimpleUploadedFile(name, png_bytes(), content_type="image/png")


@override_settings(JOB_MODE="remote", DETECTOR_BACKEND="fake", LLM_BACKEND="fake", IMAGE_BACKEND="fake", EMBEDDER_BACKEND="hash")
class RemoteFlowTests(TestCase):
    def online(self, kinds=("detect", "recipe", "image")):
        jobs.heartbeat("test-worker", list(kinds))

    def test_offline_worker_refuses_politely_without_creating_a_job(self):
        r = self.client.post(reverse("cook_detect"), {"images": [upload()]}, HTTP_HX_REQUEST="true")
        self.assertContains(r, "AI kitchen is offline", status_code=503)
        self.assertContains(r, "type your ingredients", status_code=503)
        self.assertEqual(Job.objects.count(), 0)

    def test_photo_flow_queue_wait_work_result_and_photos_are_deleted(self):
        self.online()
        r = self.client.post(reverse("cook_detect"), {"images": [upload()]}, HTTP_HX_REQUEST="true")
        self.assertContains(r, "Reading your photos")
        self.assertContains(r, "hx-trigger")
        job = Job.objects.get()
        self.assertEqual((job.kind, job.status), ("detect", "queued"))
        self.assertTrue(job.payload["images"])                      # waiting for the worker

        poll = self.client.get(reverse("job_status", args=[job.pk]), HTTP_HX_REQUEST="true")
        self.assertContains(poll, "Waiting for the AI kitchen")

        claimed = jobs.claim_next("test-worker", ["detect"])
        self.assertEqual(claimed.pk, job.pk)
        jobs.run_job(claimed)

        done = self.client.get(reverse("job_status", args=[job.pk]), HTTP_HX_REQUEST="true")
        self.assertContains(done, "We think you have")
        self.assertContains(done, 'value="tomato" checked')
        job.refresh_from_db()
        self.assertEqual((job.status, job.payload), ("done", {}))   # photos are gone

    def test_recipe_flow_creates_recipe_and_queues_its_image(self):
        self.online()
        r = self.client.post(reverse("cook_generate"), {"ingredients": "chicken, rice"}, HTTP_HX_REQUEST="true")
        self.assertContains(r, "Writing your recipe")
        job = jobs.claim_next("test-worker", ["recipe"])
        jobs.run_job(job)
        recipe = Recipe.objects.get(source="generated")
        self.assertEqual(recipe.image_status, "pending")
        self.assertEqual(Job.objects.get(kind="image").payload, {"recipe_id": recipe.pk})
        card = self.client.get(reverse("job_status", args=[job.pk]), HTTP_HX_REQUEST="true")
        self.assertContains(card, "Quick Chicken Skillet")
        self.assertContains(card, "Drawing your dish")
        jobs.run_job(jobs.claim_next("test-worker", ["image"]))
        self.assertEqual(Recipe.objects.get(pk=recipe.pk).image_status, "ready")

    def test_failed_job_shows_the_error_with_its_status_code(self):
        self.online()
        self.client.post(reverse("cook_detect"), {"images": [upload()]}, HTTP_HX_REQUEST="true")
        with mock.patch("core.detection.detect_ingredients", side_effect=__import__("core.detection", fromlist=["x"]).DetectorUnavailable("model missing")), \
                self.assertLogs("core.jobs", "WARNING"):
            jobs.run_job(jobs.claim_next("test-worker", ["detect"]))
        r = self.client.get(reverse("job_status", args=[Job.objects.get().pk]), HTTP_HX_REQUEST="true")
        self.assertContains(r, "model missing", status_code=503)

    def test_crashing_job_is_contained(self):
        self.online()
        self.client.post(reverse("cook_detect"), {"images": [upload()]}, HTTP_HX_REQUEST="true")
        with mock.patch("core.detection.detect_ingredients", side_effect=RuntimeError("secret internals")), \
                self.assertLogs("core.jobs", "ERROR"):
            job = jobs.run_job(jobs.claim_next("test-worker", ["detect"]))
        self.assertEqual(job.status, "failed")
        self.assertNotIn("secret", job.error)

    def test_no_javascript_post_gets_a_full_page(self):
        self.online()
        r = self.client.post(reverse("cook_detect"), {"images": [upload()]})
        self.assertTemplateUsed(r, "cook/index.html")
        self.assertContains(r, "Reading your photos")

    def test_unknown_job_is_404(self):
        self.assertEqual(self.client.get(reverse("job_status", args=["11111111-1111-1111-1111-111111111111"])).status_code, 404)

    def test_health_reports_worker_without_failing(self):
        r = self.client.get(reverse("health"))
        self.assertFalse(r.json()["checks"]["ai_worker"]["online"])
        self.assertEqual(r.status_code, 200)


@override_settings(JOB_MODE="remote")
class QueueRulesTests(TestCase):
    def setUp(self):
        jobs.heartbeat("w", ["detect", "recipe", "image"])

    def test_claiming_never_hands_out_the_same_job_twice(self):
        Job.objects.create(kind="detect")
        first, second = jobs.claim_next("a", ["detect"]), jobs.claim_next("b", ["detect"])
        self.assertIsNotNone(first)
        self.assertIsNone(second)
        self.assertEqual((first.status, first.worker), ("running", "a"))

    def test_workers_only_take_their_kinds_oldest_first(self):
        old = Job.objects.create(kind="image", created_at=timezone.now() - timedelta(minutes=5))
        Job.objects.create(kind="image")
        Job.objects.create(kind="detect")
        self.assertEqual(jobs.claim_next("w", ["image"]).pk, old.pk)
        self.assertIsNone(jobs.claim_next("w", ["recipe"]))

    @override_settings(JOB_LIMIT_PER_HOUR=2)
    def test_per_visitor_rate_limit(self):
        for _ in range(2):
            jobs.submit("image", {"recipe_id": 1}, client="abc")
        with self.assertRaisesRegex(jobs.RateLimited, "2 AI requests"):
            jobs.submit("image", {"recipe_id": 1}, client="abc")
        jobs.submit("image", {"recipe_id": 1}, client="someone-else")      # others are unaffected

    @override_settings(JOB_LIMIT_PER_HOUR=1)
    def test_old_jobs_do_not_count(self):
        Job.objects.create(kind="image", client="abc", created_at=timezone.now() - timedelta(hours=2))
        jobs.submit("image", {"recipe_id": 1}, client="abc")

    @override_settings(JOB_QUEUE_MAX=2)
    def test_queue_cap_protects_the_gpu(self):
        Job.objects.create(kind="image")
        Job.objects.create(kind="image")
        with self.assertRaisesRegex(jobs.RateLimited, "busy"):
            jobs.submit("image", {}, client="x")

    @override_settings(JOB_LIMIT_PER_HOUR=1)
    def test_rate_limit_is_a_429_in_the_ui(self):
        self.client.post(reverse("cook_generate"), {"ingredients": "rice"}, HTTP_HX_REQUEST="true")
        r = self.client.post(reverse("cook_generate"), {"ingredients": "rice"}, HTTP_HX_REQUEST="true")
        self.assertContains(r, "Please slow down", status_code=429)

    def test_worker_presence_expires_and_depends_on_kind(self):
        WorkerStatus.objects.all().delete()
        self.assertFalse(jobs.worker_online())
        jobs.heartbeat("w", ["image"])
        self.assertTrue(jobs.worker_online("image"))
        self.assertFalse(jobs.worker_online("detect"))
        WorkerStatus.objects.update(last_seen=timezone.now() - timedelta(minutes=5))
        self.assertFalse(jobs.worker_online("image"))

    @override_settings(JOB_MODE="inline")
    def test_inline_mode_is_always_online(self):
        WorkerStatus.objects.all().delete()
        self.assertTrue(jobs.worker_online("detect"))

    @override_settings(JOB_STALE_SECONDS=60)
    def test_abandoned_jobs_expire_with_a_message(self):
        queued = Job.objects.create(kind="detect", payload={"images": ["x"]}, created_at=timezone.now() - timedelta(minutes=5))
        job = jobs.expire_stale(queued)
        self.assertEqual((job.status, job.payload), ("failed", {}))
        r = self.client.get(reverse("job_status", args=[job.pk]), HTTP_HX_REQUEST="true")
        self.assertContains(r, "That took too long", status_code=503)

    def test_client_key_hides_the_address_and_respects_proxy_setting(self):
        rf = RequestFactory()
        req = rf.get("/", REMOTE_ADDR="10.0.0.1", HTTP_X_FORWARDED_FOR="203.0.113.9, 10.0.0.1")
        direct = jobs.client_key(req)
        self.assertNotIn("10.0.0.1", direct)
        self.assertNotEqual(direct, jobs.client_key(rf.get("/", REMOTE_ADDR="10.0.0.2")))
        with override_settings(TRUST_PROXY_HEADERS=True):
            self.assertEqual(jobs.client_key(req), jobs.client_key(rf.get("/", REMOTE_ADDR="203.0.113.9")))


@override_settings(JOB_MODE="remote", DETECTOR_BACKEND="fake")
class WorkerCommandTests(TestCase):
    def test_once_processes_a_job_and_goes_offline(self):
        job = Job.objects.create(kind="detect", payload={"images": [__import__("base64").b64encode(png_bytes()).decode()]})
        out = io.StringIO()
        call_command("run_worker", "--once", "--name", "t1", stdout=out)
        job.refresh_from_db()
        self.assertEqual(job.status, "done")
        self.assertEqual(job.worker, "t1")
        self.assertIn("Worker stopped", out.getvalue())
        self.assertFalse(WorkerStatus.objects.filter(name="t1").exists())

    def test_rejects_unknown_kinds(self):
        from django.core.management import CommandError
        with self.assertRaises(CommandError):
            call_command("run_worker", "--once", "--kinds", "detect,bogus")

    def test_idle_exit_switches_the_worker_off(self):
        out = io.StringIO()
        call_command("run_worker", "--idle-exit", "0.005", "--poll", "0.05", "--name", "t2", stdout=out)
        self.assertIn("switching off", out.getvalue())
        self.assertFalse(WorkerStatus.objects.filter(name="t2").exists())

    def test_max_hours_switches_the_worker_off(self):
        out = io.StringIO()
        call_command("run_worker", "--max-hours", "0.00001", "--poll", "0.05", "--name", "t3", stdout=out)
        self.assertIn("switching off", out.getvalue())
