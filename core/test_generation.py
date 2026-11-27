import json
import threading
from unittest import mock
from http.server import BaseHTTPRequestHandler, HTTPServer

from django.core.management import call_command
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from .generation import GenerationError, GenerationUnavailable, generate_draft, generate_recipe
from .generation.base import InvalidRecipe, LLMBackend
from .generation.fake import FakeBackend
from .generation.ollama import OllamaBackend
from .generation.prompt import build_user_prompt
from .generation.validate import validate_recipe
from .models import Recipe

PANTRY = ["chicken breast", "tomato", "rice", "onion"]


def reply(**over):
    data = {
        "name": "Tomato Chicken Rice", "description": "A simple supper.", "minutes": 30,
        "ingredients": [{"name": "chicken breast", "quantity": "2"}, {"name": "tomatoes", "quantity": "3"},
                        {"name": "rice", "quantity": "1 cup"}, {"name": "salt", "quantity": "1 tsp"}],
        "steps": ["Dice the chicken and tomatoes.", "Cook the chicken until golden.", "Add rice and tomatoes and simmer."],
    }
    data.update(over)
    return json.dumps(data)


class Scripted(LLMBackend):
    name = "scripted"

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, system, user):
        self.prompts.append(user)
        return self.replies.pop(0)


class ValidationTests(SimpleTestCase):
    def test_valid_recipe_is_normalized(self):
        d = validate_recipe(reply(), PANTRY)
        self.assertEqual([n for n, _ in d.ingredients], ["chicken breast", "tomato", "rice", "salt"])
        self.assertEqual(d.diet, "nonveg")
        self.assertEqual(sorted(d.have), ["chicken breast", "rice", "tomato"])
        self.assertEqual(d.missing, [])

    def test_json_inside_prose_is_accepted(self):
        self.assertEqual(validate_recipe("Here you go:\n" + reply() + "\nEnjoy!", PANTRY).name, "Tomato Chicken Rice")

    def test_rejections(self):
        bad = {
            "not json": "sorry I cannot",
            "no steps": reply(steps=["only one"]),
            "bad minutes": reply(minutes="soon"),
            "too long": reply(minutes=90),
            "invented ingredients": reply(ingredients=[{"name": n, "quantity": "1"} for n in
                                                       ["rice", "saffron", "lobster", "truffle", "caviar"]]),
            "none of pantry": reply(ingredients=[{"name": "kale", "quantity": "1"}, {"name": "quinoa", "quantity": "1"}]),
        }
        for label, text in bad.items():
            with self.assertRaises(InvalidRecipe, msg=label):
                validate_recipe(text, PANTRY, max_minutes=60)

    def test_diet_is_enforced(self):
        with self.assertRaises(InvalidRecipe):
            validate_recipe(reply(), PANTRY, diet="veg")
        veg = reply(ingredients=[{"name": "tomato", "quantity": "3"}, {"name": "rice", "quantity": "1 cup"}])
        self.assertEqual(validate_recipe(veg, PANTRY, diet="veg").diet, "veg")
        with self.assertRaises(InvalidRecipe):
            validate_recipe(veg, PANTRY, diet="nonveg")

    def test_prompt_treats_pantry_as_data_and_carries_constraints(self):
        p = build_user_prompt(["tomato"], diet="veg", max_minutes=20, feedback="It is not vegetarian.")
        self.assertIn("<pantry>\n- tomato\n</pantry>", p)
        self.assertIn("vegetarian", p)
        self.assertIn("20 minutes", p)
        self.assertIn("rejected: It is not vegetarian.", p)


class GenerationFlowTests(TestCase):
    def test_retry_gets_feedback_then_succeeds(self):
        backend = Scripted(reply(steps=["x"]), reply())
        draft, attempts = generate_draft(PANTRY, backend=backend)
        self.assertEqual(attempts, 2)
        self.assertIn("rejected", backend.prompts[1])
        self.assertNotIn("rejected", backend.prompts[0])

    def test_gives_up_after_retry(self):
        with self.assertRaises(GenerationError):
            generate_draft(PANTRY, backend=Scripted("nope", "still nope"))

    def test_empty_pantry(self):
        with self.assertRaises(GenerationError):
            generate_draft(" , ", backend=Scripted())

    @override_settings(EMBEDDER_BACKEND="hash")
    def test_saved_as_generated_recipe_and_not_ranked_as_stored(self):
        from .retrieval import rank_recipes
        result = generate_recipe(PANTRY, backend=Scripted(reply()))
        r = result.recipe
        self.assertEqual(r.source, Recipe.Source.GENERATED)
        self.assertIsNone(r.source_id)
        self.assertEqual(r.ingredients_raw[0], "2 chicken breast")
        self.assertEqual(r.recipe_ingredients.count(), 4)
        self.assertEqual(r.recipe_ingredients.get(ingredient__name="rice").quantity, "1 cup")
        self.assertEqual(rank_recipes(PANTRY, limit=10).items, [])  # stored-only search ignores AI recipes

    def test_unlisted_staples_used_in_steps_are_added(self):
        text = reply(steps=["Heat oil in a pan.", "Cook the chicken with salt and pepper.", "Add rice and tomatoes and water."])
        d = validate_recipe(text, PANTRY)
        added = dict(d.ingredients)
        self.assertEqual(added["oil"], "as needed")
        self.assertEqual(added["pepper"], "to taste")
        self.assertEqual(added["water"], "as needed")
        self.assertEqual(sum(1 for n, _ in d.ingredients if n == "salt"), 1)  # already listed, not duplicated

    def test_fake_backend_respects_vegetarian(self):
        draft, _ = generate_draft(["chicken", "spinach", "rice"], diet="veg", backend=FakeBackend())
        self.assertEqual(draft.diet, "veg")


class FakeOllama(BaseHTTPRequestHandler):
    seen = {}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.seen = body
        if body["model"] == "missing":
            self.send_response(404)
            self.end_headers()
            return
        data = json.dumps({"message": {"role": "assistant", "content": reply()}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class OllamaClientTests(SimpleTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        super().tearDownClass()

    def test_round_trip_sends_schema_and_returns_content(self):
        text = OllamaBackend(self.url, "m", 5).complete("sys", "user")
        self.assertEqual(validate_recipe(text, PANTRY).name, "Tomato Chicken Rice")
        self.assertFalse(FakeOllama.seen["stream"])
        self.assertIn("ingredients", FakeOllama.seen["format"]["properties"])

    def test_missing_model_tells_user_how_to_pull_it(self):
        with self.assertRaisesRegex(GenerationUnavailable, "ollama pull missing"):
            OllamaBackend(self.url, "missing", 5).complete("s", "u")

    def test_unload_sends_keep_alive_zero(self):
        OllamaBackend(self.url, "m", 5).unload()
        self.assertEqual(FakeOllama.seen["keep_alive"], 0)

    def test_server_not_running(self):
        # Simulated: how fast the OS reports a closed port differs (Windows waits about 2 s, so a real
        # connection to a dead port can hit our timeout first). What matters is how we map the error.
        import urllib.error
        refused = urllib.error.URLError(ConnectionRefusedError(10061, "refused"))
        with mock.patch("urllib.request.urlopen", side_effect=refused):
            with self.assertRaisesRegex(GenerationUnavailable, "Can't reach Ollama"):
                OllamaBackend("http://127.0.0.1:9", "m", 2).complete("s", "u")


@override_settings(LLM_BACKEND="fake", EMBEDDER_BACKEND="hash", IMAGE_BACKEND="fake")
class GenerateViewTests(TestCase):
    def post(self, **data):
        return self.client.post(reverse("cook_generate"), {"ingredients": "chicken, tomato, rice", **data}, HTTP_HX_REQUEST="true")

    def test_success_card_is_labelled_and_links_to_recipe(self):
        r = self.post()
        self.assertContains(r, "AI-generated")
        recipe = Recipe.objects.get(source="generated")
        self.assertContains(r, reverse("recipe_detail", args=[recipe.pk]))
        detail = self.client.get(reverse("recipe_detail", args=[recipe.pk]))
        self.assertContains(detail, "AI-generated recipe.")
        self.assertContains(detail, "Quick Chicken Skillet")

    def test_get_not_allowed(self):
        self.assertEqual(self.client.get(reverse("cook_generate")).status_code, 405)

    def test_bad_preferences(self):
        self.assertEqual(self.post(diet="bogus").status_code, 422)

    def test_empty_pantry_is_a_clear_error(self):
        with self.assertLogs("core.views", "WARNING"):
            r = self.client.post(reverse("cook_generate"), {"ingredients": ""}, HTTP_HX_REQUEST="true")
        self.assertEqual(r.status_code, 503)
        self.assertContains(r, "Add at least one ingredient", status_code=503)

    @override_settings(LLM_BACKEND="ollama", OLLAMA_URL="http://127.0.0.1:9")
    def test_ollama_down_is_503_with_help(self):
        from .generation import _build
        _build.cache_clear()
        with self.assertLogs("core.views", "WARNING"):
            r = self.post()
        _build.cache_clear()
        self.assertContains(r, "isn&#x27;t available right now", status_code=503)
        self.assertContains(r, "Install it from ollama.com", status_code=503)

    def test_cook_page_offers_generation_after_results(self):
        r = self.client.get(reverse("cook"), {"ingredients": "chicken, rice"})
        self.assertContains(r, "Write a new recipe")

    def test_commands_run(self):
        from io import StringIO
        out = StringIO()
        call_command("generate_recipe", "chicken, rice", stdout=out)
        self.assertIn("Ingredients:", out.getvalue())
