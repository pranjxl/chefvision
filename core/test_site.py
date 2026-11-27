"""Pages added in the redesign, security headers, and production settings."""
import os
import subprocess
import sys
from pathlib import Path

from django.test import TestCase

from .models import Recipe


class SitePagesTests(TestCase):
    def test_home_gallery_about_render(self):
        for name in ("/", "/gallery/", "/about/", "/cook/", "/recipes/"):
            r = self.client.get(name)
            self.assertEqual(r.status_code, 200, name)

    def test_csp_and_permissions_headers(self):
        r = self.client.get("/")
        self.assertIn("default-src 'self'", r["Content-Security-Policy"])
        self.assertNotIn("unsafe-eval", r["Content-Security-Policy"])
        self.assertIn("camera=(self)", r["Permissions-Policy"])

    def test_health_is_ok_with_database(self):
        r = self.client.get("/health/")
        self.assertEqual(r.status_code, 200)

    def test_gallery_hides_generated_recipes_without_picture(self):
        Recipe.objects.create(name="Ghost dish", source="generated", image_status="ready", image_data=None)
        self.assertNotContains(self.client.get("/gallery/"), "Ghost dish")


class ProductionSettingsTests(TestCase):
    def _run(self, **env):
        base = {k: v for k, v in os.environ.items() if k not in ("DJANGO_SECRET_KEY", "PRODUCTION")}
        base.update(env)
        root = Path(__file__).resolve().parent.parent
        return subprocess.run(
            [sys.executable, "-c", "import os;os.environ['DJANGO_SETTINGS_MODULE']='config.settings';"
             "from django.conf import settings;print(settings.PRODUCTION, settings.DEBUG)"],
            cwd=root, env=base, capture_output=True, text=True)

    def test_production_rejects_default_secret(self):
        p = self._run(PRODUCTION="1")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("DJANGO_SECRET_KEY", p.stderr)

    def test_production_accepts_real_secret_and_turns_debug_off(self):
        p = self._run(PRODUCTION="1", DJANGO_SECRET_KEY="x" * 50, DATABASE_URL="postgres://u:p@localhost/db",
                      DJANGO_ALLOWED_HOSTS="example.com")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.strip(), "True False")
