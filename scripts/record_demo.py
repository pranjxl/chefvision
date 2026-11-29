#!/usr/bin/env python3
"""Record a short product demo of ChefVision with Playwright, cut out the waiting, and compress it with ffmpeg.

It drives a real browser through the app (home, typed search, filters, recipe page, photo flow, AI recipe + picture,
gallery, about), records the screen, then removes the dead time while the AI is working (the spinner stays on screen
for a moment, then the video jumps to the result). The output is an H.264 mp4 under a size limit.

Setup (once):
    pip install playwright
    playwright install chromium
    winget install Gyan.FFmpeg          # or: choco install ffmpeg / brew install ffmpeg

Record the real thing (site running on your machine with your GPU models; start `ollama serve` first):
    python manage.py runserver
    python scripts/record_demo.py --photo path\\to\\fridge.jpg

Record without AI features (for example the public site while your worker is off):
    python scripts/record_demo.py --base https://chefvision.onrender.com --no-ai
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sys.exit("Playwright is not installed. Run: pip install playwright && playwright install chromium")

ROOT = Path(__file__).resolve().parent.parent

# A visible mouse pointer and click effect (headless video recordings do not show the real cursor).
CURSOR_JS = """
(() => {
  let x = -50, y = -50;
  const el = () => {
    let c = document.getElementById('__cur');
    if (!c && document.documentElement) {
      c = document.createElement('div'); c.id = '__cur';
      c.style.cssText = 'position:fixed;z-index:2147483647;width:20px;height:20px;margin:-10px 0 0 -10px;border-radius:50%;' +
        'background:rgba(220,63,42,.8);border:2px solid #fff;box-shadow:0 2px 8px rgba(0,0,0,.4);pointer-events:none;' +
        'transition:transform .12s;left:' + x + 'px;top:' + y + 'px';
      document.documentElement.appendChild(c);
    }
    return c;
  };
  const place = () => { const c = el(); if (c) { c.style.left = x + 'px'; c.style.top = y + 'px'; } };
  addEventListener('mousemove', e => { x = e.clientX; y = e.clientY; place(); }, true);
  addEventListener('mousedown', () => { const c = el(); if (c) c.style.transform = 'scale(.65)'; }, true);
  addEventListener('mouseup', () => { const c = el(); if (c) c.style.transform = 'scale(1)'; }, true);
  document.addEventListener('DOMContentLoaded', place);
})();
"""


class Timeline:
    """Remembers which stretches of the recording are dead time, so ffmpeg can cut them out."""

    def __init__(self):
        self.t0 = time.monotonic()
        self.cuts = []

    def now(self):
        return time.monotonic() - self.t0

    @contextmanager
    def skip(self, head=1.2, tail=0.4):
        """Keep the first `head` seconds (the spinner) and the last `tail`, cut everything between."""
        start = self.now()
        try:
            yield
        finally:
            end = self.now()
            if end - start > head + tail + 0.6:
                self.cuts.append((start + head, end - tail))


class Demo:
    def __init__(self, page, base, timeline, pace=0.7, ai_timeout=900):
        self.page, self.base, self.tl, self.pace = page, base.rstrip("/"), timeline, pace
        self.ai_timeout = ai_timeout
        self.last = (640, 360)

    # ---- small human-like helpers
    def beat(self, seconds):
        self.page.wait_for_timeout(int(seconds * 1000 * self.pace))

    def goto(self, path):
        self.page.goto(self.base + path, wait_until="load")
        self.page.mouse.move(*self.last, steps=2)   # puts the pointer back on screen after a navigation
        self.beat(0.5)

    def point(self, locator, steps=22):
        locator.scroll_into_view_if_needed()
        box = locator.bounding_box()
        if box:
            self.last = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            self.page.mouse.move(*self.last, steps=steps)
            self.beat(0.15)

    def click(self, locator, timeout=None):
        self.point(locator)
        locator.click(**({"timeout": timeout} if timeout else {}))
        self.beat(0.35)

    def type(self, locator, text, delay=55):
        self.click(locator)
        self.page.keyboard.type(text, delay=int(delay * self.pace))
        self.beat(0.4)

    def scroll(self, pixels, seconds=1.4):
        seconds *= self.pace
        steps = max(8, int(seconds * 30))
        for _ in range(steps):
            self.page.evaluate("(d) => window.scrollBy(0, d)", pixels / steps)
            self.page.wait_for_timeout(int(1000 * seconds / steps))
        self.beat(0.25)

    def nav(self, name):
        self.click(self.page.locator(".nav a", has_text=name).first)
        self.page.wait_for_load_state("load")
        self.beat(0.5)

    def wait_ai(self, label, ok, bad=None, retry=None, tries=2):
        """Wait (not recorded: the caller wraps this in tl.skip) until the selector `ok` appears.

        Prints progress while waiting. If `bad` shows up (an error box), retry if possible, else stop and say why."""
        page, started, last, attempts = self.page, time.monotonic(), 0.0, 0
        while True:
            if page.locator(ok).count():
                print(f"  {label}: ready after {time.monotonic() - started:.0f}s")
                return
            if bad and page.locator(bad).count():
                text = " ".join(page.locator(bad).first.inner_text().split())
                if retry and attempts < tries:
                    attempts += 1
                    print(f"  {label}: failed ({text[:90]}). Trying again {attempts}/{tries}...")
                    retry()
                    page.wait_for_timeout(1500)
                    continue
                sys.exit(f"{label} failed: {text}")
            elapsed = time.monotonic() - started
            if elapsed > self.ai_timeout:
                sys.exit(f"{label} did not finish within {self.ai_timeout:.0f}s. Check the worker window for errors "
                         "(the first request loads the models and can take several minutes). Use --ai-timeout to wait longer.")
            if elapsed - last >= 15:
                print(f"  waiting for {label}... {elapsed:.0f}s")
                last = elapsed
            page.wait_for_timeout(1000)

    # ---- scenes
    def home(self):
        self.page.goto(self.base + "/", wait_until="load")
        self.page.evaluate("document.fonts.ready.then(() => true)")
        # The recording starts on a blank page. Cut everything before the first real frame of the site.
        self.tl.cuts.append((0.0, max(0.0, self.tl.now() - 0.15)))
        self.page.mouse.move(*self.last, steps=2)
        self.beat(1.3)
        self.scroll(650, 1.6)
        self.beat(0.5)
        self.scroll(-650, 0.9)
        self.type(self.page.locator("#home-ingredients"), "chicken, rice, onion")
        wait_ms = int(self.ai_timeout * 1000)
        # The first search can be slow (the server loads its embedding model), so the click, the page load and the
        # wait for results are all cut from the video, apart from a short moment of the page reacting.
        with self.tl.skip(head=0.9, tail=0.3):
            self.click(self.page.locator(".ticket button[type=submit]"), timeout=wait_ms)
            self.page.wait_for_selector("#results .recipe-card", timeout=wait_ms)

    def typed_results(self, ai):
        self.beat(0.9)
        self.scroll(520, 1.4)
        self.beat(0.6)
        self.click(self.page.get_by_role("link", name="Show more recipes"))
        self.beat(0.9)
        self.scroll(520, 1.3)
        self.scroll(-1000, 0.9)
        self.page.select_option("#id_diet", "nonveg")
        self.beat(1.2)
        self.page.select_option("#id_max_minutes", index=2) if self.page.locator("#id_max_minutes").count() else None
        self.beat(1.2)
        self.page.select_option("#id_diet", "")
        self.beat(0.8)
        if ai:
            self.ai_recipe()

    def ai_recipe(self):
        self.scroll(900, 1.2)
        self.click(self.page.get_by_role("button", name="Write a new recipe"))
        with self.tl.skip():
            self.wait_ai("the recipe", ".generated-result", bad="#generated .error")
        self.beat(1.0)
        with self.tl.skip(head=1.0, tail=0.5):   # the dish picture is drawn after the recipe is shown
            self.wait_ai("the dish picture", ".generated-result .dish-image img",
                         bad=".generated-result .dish-image [role=alert]",
                         retry=lambda: self.page.locator(".generated-result .dish-image button").first.click())
        self.beat(1.6)
        self.click(self.page.locator(".generated-result a.recipe-card"))
        self.page.wait_for_load_state("load")
        self.beat(1.2)
        self.scroll(600, 1.5)
        self.beat(0.6)
        self.scroll(-600, 0.8)

    def photo_flow(self, photo):
        self.nav("Cook with what I have")
        self.beat(0.6)
        self.page.set_input_files("#photo-input", str(photo))
        self.beat(1.2)
        self.click(self.page.locator("#detect-btn"))
        with self.tl.skip(head=1.4, tail=0.4):
            self.wait_ai("photo reading", "#review-title", bad="#review .error")
        self.beat(1.5)
        review = self.page.locator("#review")
        boxes = review.locator("input[name=detected]")
        if boxes.count() > 1:
            self.click(boxes.nth(1))          # untick one, like a real correction
        self.beat(0.6)
        self.type(review.locator("#rv_ingredients"), "garlic")
        self.click(review.get_by_role("button", name="Find recipes"))
        self.page.wait_for_selector("#results .recipe-card")
        self.beat(1.0)
        self.scroll(450, 1.2)
        self.beat(0.6)

    def library(self):
        self.nav("Recipes")
        self.beat(0.9)
        self.scroll(450, 1.2)
        self.scroll(-450, 0.7)
        self.type(self.page.locator("#id_q"), "paneer")
        self.beat(1.4)
        self.page.fill("#id_q", "")
        self.page.locator("#id_q").dispatch_event("input")
        self.beat(0.8)
        self.page.select_option("#id_diet", "veg")
        self.beat(0.9)
        self.click(self.page.locator(".toggle", has_text="High protein"))
        self.beat(1.3)
        self.scroll(380, 1.0)
        self.click(self.page.locator("#results a.recipe-card").first)
        self.page.wait_for_load_state("load")
        self.beat(1.2)
        checks = self.page.locator("input[type=checkbox]")
        if checks.count():
            self.click(checks.first)
            self.click(checks.nth(1)) if checks.count() > 1 else None
        self.scroll(550, 1.4)
        self.beat(0.7)

    def gallery_and_about(self):
        self.nav("AI gallery")
        self.beat(1.4)
        self.scroll(350, 1.0)
        self.nav("How it works")
        self.beat(1.0)
        self.scroll(700, 1.6)
        self.beat(0.6)
        self.scroll(-700, 0.8)
        self.click(self.page.locator(".brand"))
        self.beat(1.6)


def probe_duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(json.loads(out)["format"]["duration"])


def keep_segments(duration, cuts):
    """The parts of the recording to keep: everything except the cut ranges."""
    merged = []
    for start, end in sorted(cuts):
        start, end = max(0.0, start), min(duration, end)
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    keep, cursor = [], 0.0
    for start, end in merged:
        if start - cursor > 0.05:
            keep.append((cursor, start))
        cursor = end
    if duration - cursor > 0.05:
        keep.append((cursor, duration))
    return keep


def encode(raw, keep, out, max_bytes, fps, width):
    parts = [f"[0:v]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{i}]" for i, (a, b) in enumerate(keep)]
    joined = "".join(f"[v{i}]" for i in range(len(keep)))
    chain = ";".join(parts) + f";{joined}concat=n={len(keep)}:v=1:a=0,fps={fps},scale={width}:-2:flags=lanczos[v]"
    for crf in (24, 26, 28, 30, 32, 34, 36):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-filter_complex", chain, "-map", "[v]",
                        "-an", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(out)], check=True)
        size = out.stat().st_size
        print(f"  crf {crf}: {size / 1e6:.2f} MB")
        if size <= max_bytes:
            return crf
    sys.exit("Could not get under the size limit. Try a smaller --width (for example 960) or fewer scenes.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://localhost:8000", help="site to record (default: local server)")
    ap.add_argument("--out", default=str(ROOT / "docs" / "demo.mp4"))
    ap.add_argument("--photo", help="a photo of ingredients for the photo-reading scene")
    ap.add_argument("--no-ai", action="store_true", help="skip scenes that need the AI worker")
    ap.add_argument("--max-mb", type=float, default=9.5, help="size limit for the mp4 (GitHub's upload limit is 10 MB)")
    ap.add_argument("--width", type=int, default=1280, help="output width in pixels")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--pace", type=float, default=0.7, help="1.0 = relaxed, 0.5 = very quick (default 0.7)")
    ap.add_argument("--ai-timeout", type=float, default=900, help="seconds to wait for each AI step (default 900)")
    ap.add_argument("--headed", action="store_true", help="show the browser while recording")
    ap.add_argument("--keep-raw", action="store_true", help="keep the untrimmed recording next to the output")
    args = ap.parse_args()

    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"{tool} was not found. Install ffmpeg (winget install Gyan.FFmpeg) and open a new terminal.")
    photo = Path(args.photo).expanduser() if args.photo else None
    if photo and not photo.is_file():
        sys.exit(f"Photo not found: {photo}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ai = not args.no_ai

    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not args.headed)
        context = browser.new_context(viewport={"width": 1280, "height": 720}, record_video_dir=tmp,
                                      record_video_size={"width": 1280, "height": 720}, locale="en-IN")
        context.add_init_script(CURSOR_JS)
        timeline = Timeline()
        page = context.new_page()
        page.set_default_timeout(20_000)
        demo = Demo(page, args.base, timeline, args.pace, args.ai_timeout)

        try:   # a separate request context, so nothing here is recorded
            health = pw.request.new_context().get(demo.base + "/health/", timeout=120_000).json()
        except Exception as exc:  # noqa: BLE001
            browser.close()
            sys.exit(f"Could not reach {demo.base}. Is the server running? ({str(exc).splitlines()[0]})")
        if ai:
            if not health.get("checks", {}).get("ai_worker", {}).get("online"):
                browser.close()
                sys.exit("The AI kitchen is offline. Start the worker (or runserver with JOB_MODE=inline), or use --no-ai.")

        print("Recording...")
        demo.home()
        demo.typed_results(ai)
        if ai and photo:
            demo.photo_flow(photo)
        demo.library()
        demo.gallery_and_about()
        wall = timeline.now()
        video_path = Path(page.video.path())
        context.close()
        browser.close()

        raw = Path(tmp) / "raw.webm"
        shutil.move(str(video_path), raw)
        duration = probe_duration(raw)
        keep = keep_segments(duration, timeline.cuts)
        trimmed = sum(b - a for a, b in keep)
        print(f"Recorded {duration:.0f}s (wall clock {wall:.0f}s), cut {duration - trimmed:.0f}s of waiting, "
              f"{len(timeline.cuts)} cut(s). Encoding {trimmed:.0f}s...")
        crf = encode(raw, keep, out, int(args.max_mb * 1e6), args.fps, args.width)
        poster = out.with_name(out.stem + "-poster.jpg")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "1.5", "-i", str(out), "-frames:v", "1", "-q:v", "3",
                        str(poster)], check=True)
        if args.keep_raw:
            shutil.copy(raw, out.with_suffix(".raw.webm"))
    print(f"Done: {out} ({out.stat().st_size / 1e6:.2f} MB, {trimmed:.0f}s, crf {crf}) and {poster.name}")


if __name__ == "__main__":
    main()
