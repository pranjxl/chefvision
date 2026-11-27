import io
import json
import struct
import tempfile
import zlib
from pathlib import Path
from unittest import mock

from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import CommandError, call_command
from django.test import Client, SimpleTestCase, TestCase, override_settings
from django.urls import reverse
from PIL import Image

from .detection import DetectionError, DetectionResult, DetectorUnavailable
from .detection.base import Detection, merge_frames
from .detection.images import MAX_IMAGES, ImageError, load_uploads, open_image
from .detection.metrics import Counts, precision_recall_f1, score_image
from .detection.owlv2 import best_per_label
from .detection.vlm import MAX_ITEMS, parse_response
from .detection.vocabulary import VOCABULARY, VocabItem
from .ingredients import normalize_ingredient
from .matching import is_staple
from .test_retrieval import make_recipe


def png_bytes(size=(32, 24), color=(200, 40, 40), mode="RGB", fmt="PNG", **save_kwargs):
    buffer = io.BytesIO()
    Image.new(mode, size, color).save(buffer, format=fmt, **save_kwargs)
    return buffer.getvalue()


def upload(name="photo.png", data=None, content_type="image/png"):
    return SimpleUploadedFile(name, data if data is not None else png_bytes(), content_type=content_type)


class VocabularyTests(SimpleTestCase):
    def test_entries_are_unique_normalized_and_not_staples(self):
        names = [v.name for v in VOCABULARY]
        self.assertGreater(len(names), 100)
        self.assertEqual(len(names), len(set(names)))
        for v in VOCABULARY:
            self.assertEqual(v.name, normalize_ingredient(v.name), v.name)
            self.assertFalse(is_staple(v.name), f"{v.name} is a staple and cannot be seen in a photo")
            self.assertTrue(v.prompt.startswith("a photo of "))

    def test_names_match_how_recipes_spell_irregular_plurals(self):
        # normalize_ingredient keeps "chickpeas" plural, so the vocabulary must too or detections never match.
        from .detection.vocabulary import VOCAB_NAMES
        for word in ("chickpeas", "lentils", "peas", "green beans", "strawberries", "cherries"):
            self.assertIn(normalize_ingredient(word), VOCAB_NAMES, word)

    def test_mass_nouns_have_explicit_phrases(self):
        by_name = {v.name: v for v in VOCABULARY}
        self.assertEqual(by_name["tomato"].prompt, "a photo of a tomato")
        self.assertEqual(by_name["rice"].prompt, "a photo of uncooked rice grains")


class BestPerLabelTests(SimpleTestCase):
    VOCAB = (VocabItem("tomato", "a tomato"), VocabItem("onion", "an onion"), VocabItem("rice", "rice"))

    def test_keeps_the_best_patch_per_ingredient_in_score_order(self):
        found = best_per_label([0.2, 0.6, 0.1, 0.4], [0, 0, 1, 1], self.VOCAB)
        self.assertEqual([(d.name, d.score) for d in found], [("tomato", 0.6), ("onion", 0.4)])

    def test_floor_drops_weak_patches(self):
        found = best_per_label([0.04, 0.3], [2, 1], self.VOCAB, floor=0.05)
        self.assertEqual([d.name for d in found], ["onion"])

    def test_empty_input(self):
        self.assertEqual(best_per_label([], [], self.VOCAB), [])


class MergeFramesTests(SimpleTestCase):
    def test_best_score_wins_and_frames_are_counted(self):
        merged = merge_frames([
            [Detection("tomato", 0.4), Detection("onion", 0.7)],
            [Detection("tomato", 0.8)],
            [Detection("tomato", 0.5), Detection("tomato", 0.3)],  # duplicate inside one frame counts once
        ])
        by = {d.name: d for d in merged}
        self.assertEqual(by["tomato"].score, 0.8)
        self.assertEqual(by["tomato"].frames, 3)
        self.assertEqual(by["onion"].frames, 1)
        self.assertEqual([d.name for d in merged], ["tomato", "onion"])

    def test_no_frames(self):
        self.assertEqual(merge_frames([]), [])

    def test_result_splits_likely_and_maybe(self):
        result = DetectionResult([Detection("a", 0.9), Detection("b", 0.2)], backend="x", likely_threshold=0.5, images=1)
        self.assertEqual([d.name for d in result.likely], ["a"])
        self.assertEqual([d.name for d in result.maybe], ["b"])


class VlmParsingTests(SimpleTestCase):
    def test_plain_json(self):
        found = parse_response('{"ingredients": [{"name": "Tomatoes", "confidence": "high"}, {"name": "garlic", "confidence": "low"}]}')
        self.assertEqual([(d.name, d.score) for d in found], [("tomato", 0.9), ("garlic", 0.3)])

    def test_code_fence_and_chatter(self):
        text = 'Sure! Here you go:\n```json\n{"ingredients": [{"name": "onion", "confidence": "medium"}]}\n```\nAnything else?'
        self.assertEqual([d.name for d in parse_response(text)], ["onion"])

    def test_duplicates_unknown_confidence_and_bad_entries(self):
        found = parse_response(json.dumps({"ingredients": [
            {"name": "egg", "confidence": "low"}, {"name": "eggs", "confidence": "high"},
            {"name": "milk", "confidence": "certain"}, {"name": 5}, "bread", {"name": "   "},
        ]}))
        by = {d.name: d.score for d in found}
        self.assertEqual(by, {"egg": 0.9, "milk": 0.6})

    def test_empty_list_is_fine(self):
        self.assertEqual(parse_response('{"ingredients": []}'), [])

    def test_unreadable_replies_raise(self):
        for bad in ["", "no json here", '{"ingredients": "tomato"}', '{"things": []}', "{broken"]:
            with self.assertRaises(DetectionError, msg=bad):
                parse_response(bad)

    def test_output_is_capped_and_names_are_trimmed(self):
        entries = [{"name": f"item{chr(97 + i % 26)}{chr(97 + i // 26)}", "confidence": "high"} for i in range(100)]
        self.assertEqual(len(parse_response(json.dumps({"ingredients": entries}))), MAX_ITEMS)
        long_name = "x" * 500
        found = parse_response(json.dumps({"ingredients": [{"name": long_name, "confidence": "high"}]}))
        self.assertLessEqual(len(found[0].name), 60)


class ImageLoadingTests(SimpleTestCase):
    def test_valid_formats_load_as_rgb(self):
        for fmt in ("PNG", "JPEG", "WEBP"):
            img = open_image(png_bytes(fmt=fmt))
            self.assertEqual(img.mode, "RGB", fmt)

    def test_rejects_non_images_and_other_formats(self):
        with self.assertRaises(ImageError):
            open_image(b"definitely not an image")
        with self.assertRaises(ImageError):
            open_image(png_bytes(fmt="GIF", mode="P", color=1))

    def test_rejects_absurd_dimensions_without_decoding(self):
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        header = chunk(b"IHDR", struct.pack(">IIBBBBB", 20000, 20000, 8, 2, 0, 0, 0))
        bomb = b"\x89PNG\r\n\x1a\n" + header + chunk(b"IDAT", zlib.compress(b"\x00")) + chunk(b"IEND", b"")
        with self.assertRaises(ImageError):
            open_image(bomb)

    def test_transparency_becomes_white_not_black(self):
        img = open_image(png_bytes(mode="RGBA", color=(0, 0, 0, 0)))
        self.assertEqual(img.getpixel((1, 1)), (255, 255, 255))

    def test_exif_rotation_is_applied(self):
        exif = Image.Exif()
        exif[0x0112] = 6  # rotate 90 degrees clockwise when displayed
        img = open_image(png_bytes(size=(40, 20), fmt="JPEG", exif=exif))
        self.assertEqual(img.size, (20, 40))

    def test_large_images_are_downscaled(self):
        img = open_image(png_bytes(size=(3000, 2000)))
        self.assertLessEqual(max(img.size), 1280)

    def test_load_uploads_limits(self):
        with self.assertRaises(ImageError):
            load_uploads([])
        with self.assertRaises(ImageError):
            load_uploads([upload(f"{i}.png") for i in range(MAX_IMAGES + 1)])
        big = upload()
        big.size = 50 * 1024 * 1024
        with self.assertRaises(ImageError):
            load_uploads([big])
        self.assertEqual(len(load_uploads([upload("a.png"), upload("b.png")])), 2)


class MetricsTests(SimpleTestCase):
    def test_score_image_uses_lenient_matching(self):
        c = score_image(["tomato", "chicken", "mango"], ["tomato", "chicken breast", "onion"])
        self.assertEqual(c, Counts(2, 3, 2, 3))

    def test_precision_recall_f1(self):
        p, r, f = precision_recall_f1(Counts(2, 4, 2, 3))
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(r, 2 / 3)
        self.assertAlmostEqual(f, 2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))

    def test_zero_cases_do_not_divide_by_zero(self):
        self.assertEqual(precision_recall_f1(Counts(0, 0, 0, 0)), (0.0, 0.0, 0.0))

    def test_counts_add(self):
        self.assertEqual(Counts(1, 2, 3, 4) + Counts(1, 1, 1, 1), Counts(2, 3, 4, 5))


@override_settings(DETECTOR_BACKEND="fake", EMBEDDER_BACKEND="hash")
class DetectViewTests(TestCase):
    url = property(lambda self: reverse("cook_detect"))

    def test_review_lists_likely_ticked_and_maybe_unticked(self):
        r = self.client.post(self.url, {"images": [upload()]})
        self.assertEqual(r.status_code, 200)
        self.assertTemplateUsed(r, "cook/index.html")
        html = r.content.decode()
        self.assertIn("We think you have", html)
        self.assertIn("Not sure. Tick the ones that are right", html)
        self.assertIn('value="tomato" checked', html)
        self.assertIn('value="garlic">', html)             # 0.27 < 0.30: offered but not pre-ticked
        self.assertIn("Did we miss anything?", html)

    def test_htmx_returns_only_the_review_fragment(self):
        r = self.client.post(self.url, {"images": [upload(), upload("b.png")]}, HTTP_HX_REQUEST="true")
        self.assertTemplateUsed(r, "cook/_review.html")
        self.assertNotContains(r, "<html")
        self.assertContains(r, "From 2 photos")

    def test_user_errors_are_422_with_a_readable_message(self):
        self.assertContains(self.client.post(self.url, {}, HTTP_HX_REQUEST="true"), "at least one photo", status_code=422)
        bad = upload("notes.png", data=b"not an image")
        self.assertContains(self.client.post(self.url, {"images": [bad]}, HTTP_HX_REQUEST="true"), "readable", status_code=422)
        many = [upload(f"{i}.png") for i in range(MAX_IMAGES + 1)]
        self.assertContains(self.client.post(self.url, {"images": many}, HTTP_HX_REQUEST="true"), "at most", status_code=422)

    def test_detector_unavailable_is_503_and_points_to_typing(self):
        with mock.patch("core.detection.detect_ingredients", side_effect=DetectorUnavailable("model missing")), \
                self.assertLogs("core.jobs", level="WARNING"):
            r = self.client.post(self.url, {"images": [upload()]}, HTTP_HX_REQUEST="true")
        self.assertContains(r, "available right now", status_code=503)
        self.assertContains(r, "model missing", status_code=503)
        self.assertContains(r, "type your ingredients", status_code=503)

    def test_detection_failure_is_503(self):
        with mock.patch("core.detection.detect_ingredients", side_effect=DetectionError("API timeout")), \
                self.assertLogs("core.jobs", level="WARNING"):
            r = self.client.post(self.url, {"images": [upload()]}, HTTP_HX_REQUEST="true")
        self.assertContains(r, "API timeout", status_code=503)

    def test_get_is_not_allowed_and_csrf_is_enforced(self):
        self.assertEqual(self.client.get(self.url).status_code, 405)
        strict = Client(enforce_csrf_checks=True)
        self.assertEqual(strict.post(self.url, {"images": [upload()]}).status_code, 403)

    def test_nothing_found_still_lets_the_user_type(self):
        from .detection import DetectionResult as Result
        empty = Result([], backend="fake", likely_threshold=0.3, images=1)
        with mock.patch("core.detection.detect_ingredients", return_value=empty):
            r = self.client.post(self.url, {"images": [upload()]}, HTTP_HX_REQUEST="true")
        self.assertContains(r, "couldn't spot any ingredients")
        self.assertContains(r, "Did we miss anything?")


@override_settings(DETECTOR_BACKEND="fake", EMBEDDER_BACKEND="hash")
class CookFlowTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        for i in range(6):
            make_recipe(100 + i, f"Tomato Dish {i}", ["tomato", "onion", f"extra{chr(97 + i)}", "garlic"])
        call_command("embed_recipes", stdout=io.StringIO())

    def get(self, **params):
        return self.client.get(reverse("cook"), params)

    def test_detected_and_typed_ingredients_are_merged(self):
        r = self.client.get(reverse("cook") + "?detected=tomato&detected=onion&ingredients=garlic")
        self.assertEqual(r.context["result"].ingredients, ["tomato", "onion", "garlic"])

    def test_only_detected_ingredients_is_enough(self):
        r = self.client.get(reverse("cook") + "?detected=tomato")
        self.assertIsNotNone(r.context["result"])

    def test_four_recipes_by_default_with_show_more(self):
        r = self.get(ingredients="tomato, onion")
        self.assertEqual(len(r.context["result"].items), 4)
        self.assertIn("limit=8", r.context["more_query"])
        self.assertContains(r, "Show more recipes")

    def test_show_more_returns_the_rest_and_no_further_link(self):
        r = self.get(ingredients="tomato, onion", limit="8")
        self.assertEqual(len(r.context["result"].items), 6)
        self.assertEqual(r.context["more_query"], "")
        self.assertNotContains(r, "Show more recipes")

    def test_invalid_limit_does_not_crash(self):
        self.assertEqual(self.get(ingredients="tomato", limit="99").status_code, 200)

    def test_number_of_detected_items_is_capped(self):
        query = "&".join(f"detected=item{i}" for i in range(100))
        r = self.client.get(reverse("cook") + "?" + query)
        self.assertLessEqual(len(r.context["result"].ingredients) if r.context["result"] else 0, 40)

    def test_close_matches_are_explained(self):
        make_recipe(200, "Basmati Pilaf", ["basmati rice", "onion", "cumin"])
        call_command("embed_recipes", stdout=io.StringIO())
        r = self.get(ingredients="rice, onion")
        self.assertContains(r, "Close match: rice for basmati rice")

    def test_index_has_capture_controls_and_privacy_note(self):
        r = self.client.get(reverse("cook"))
        self.assertContains(r, 'id="detect-form"')
        self.assertContains(r, "js/capture.js")
        self.assertContains(r, "not saved")

    @override_settings(DETECTOR_BACKEND="vlm")
    def test_privacy_note_changes_for_the_hosted_backend(self):
        self.assertContains(self.client.get(reverse("cook")), "sent to Anthropic")


@override_settings(DETECTOR_BACKEND="fake", EMBEDDER_BACKEND="hash")
class DetectionCommandTests(TestCase):
    def make_folder(self, tmp):
        folder = Path(tmp)
        (folder / "a.png").write_bytes(png_bytes())
        (folder / "b.png").write_bytes(png_bytes(color=(10, 200, 10)))
        return folder

    def test_detect_image_prints_levels(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.make_folder(tmp)
            out = io.StringIO()
            call_command("detect_image", str(folder / "a.png"), stdout=out)
        text = out.getvalue()
        self.assertIn("backend=fake", text)
        self.assertRegex(text, r"tomato\s+0\.860\s+1/1\s+likely")
        self.assertRegex(text, r"garlic\s+0\.270\s+1/1\s+maybe")

    def test_detect_image_rejects_bad_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "x.png"
            bad.write_bytes(b"nope")
            with self.assertRaises(CommandError):
                call_command("detect_image", str(bad), stdout=io.StringIO())

    def test_evaluate_detection_init_then_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.make_folder(tmp)
            out = io.StringIO()
            call_command("evaluate_detection", dir=str(folder), init=True, stdout=out)
            labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
            self.assertEqual(labels, {"a.png": [], "b.png": []})
            with self.assertRaises(CommandError):  # nothing labelled yet
                call_command("evaluate_detection", dir=str(folder), stdout=io.StringIO())

            labels["a.png"] = ["tomato", "onion"]
            labels["b.png"] = ["Tomatoes", "garlic", "eggs"]
            (folder / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
            out = io.StringIO()
            call_command("evaluate_detection", dir=str(folder), backend=["fake"], markdown=str(folder / "r.md"), stdout=out)
            text = out.getvalue()
            self.assertIn("2 labelled photos, 5 labelled ingredients", text)
            # threshold 0.15 (the fake backend's default): 5 predictions per photo, 4 correct overall; 4 of 5 truths found
            self.assertIn("| **0.15** | 0.400 | 0.800 |", text)
            # threshold 0.5: tomato, onion, chicken breast per photo -> precision 3/6, recall 3/5
            self.assertIn("| 0.5 | 0.500 | 0.600 |", text)
            self.assertTrue((folder / "r.md").exists())

    def test_evaluate_detection_missing_folder(self):
        with self.assertRaises(CommandError):
            call_command("evaluate_detection", dir="/definitely/not/here", stdout=io.StringIO())

    def test_check_vocabulary_reports_coverage_and_gaps(self):
        make_recipe(1, "Tomato Soup", ["tomato", "onion", "salt", "dragon scale"])
        make_recipe(2, "Onion Soup", ["onion", "dragon scale", "butter"])
        out = io.StringIO()
        call_command("check_vocabulary", top=5, stdout=out)
        text = out.getvalue()
        self.assertIn("can express", text)
        self.assertRegex(text, r"\s2\s+dragon scale")      # frequent and not detectable
        self.assertNotIn("salt", text.split("cannot recognise")[1])  # staples are not suggested

    def test_evaluate_matching_accepts_wrong_ingredients(self):
        for i, ings in enumerate([["tomato", "onion", "garlic", "basil", "pasta"], ["chicken breast", "rice", "onion", "garlic", "ginger"],
                                  ["potato", "pea", "cumin", "ginger", "tomato"], ["lentil", "onion", "garlic", "cumin", "spinach"]]):
            make_recipe(300 + i, f"Recipe {i}", ings)
        call_command("embed_recipes", stdout=io.StringIO())
        out = io.StringIO()
        call_command("evaluate_matching", n=4, wrong=1, stdout=out)
        self.assertIn("1 wrong ingredient(s) added", out.getvalue())
