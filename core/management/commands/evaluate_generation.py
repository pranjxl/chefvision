"""Measure how often the LLM produces a usable, on-pantry recipe.

Pantries are made from real stored recipes (60% of their ingredients), so the model is asked
the same kind of question a user would ask. We report how often the first answer passes validation,
how often it passes after the retry, how much of the pantry the recipe uses, and latency.
"""
import random
import statistics
import time

from django.core.management.base import BaseCommand

from core.generation import ATTEMPTS, GenerationError, GenerationUnavailable, get_backend
from core.generation.base import InvalidRecipe
from core.generation.prompt import SYSTEM, build_user_prompt
from core.generation.validate import validate_recipe
from core.matching import match_credit
from core.models import Recipe


class Command(BaseCommand):
    help = "Benchmark recipe generation on pantries drawn from stored recipes."

    def add_arguments(self, parser):
        parser.add_argument("--n", type=int, default=20)
        parser.add_argument("--seed", type=int, default=7)
        parser.add_argument("--markdown", default="")

    def handle(self, *args, **opts):
        rng = random.Random(opts["seed"])
        ids = list(Recipe.objects.filter(source=Recipe.Source.STORED).values_list("pk", flat=True))
        if not ids:
            self.stderr.write("No stored recipes. Run import_recipes first.")
            return
        backend = get_backend()
        first_ok = final_ok = 0
        times, uses = [], []
        done = 0
        for pk in rng.sample(ids, min(opts["n"], len(ids))):
            names = list(Recipe.objects.get(pk=pk).ingredients.values_list("name", flat=True))
            if len(names) < 4:
                continue
            pantry = rng.sample(names, max(2, round(len(names) * 0.6)))
            done += 1
            feedback, started, ok_at = "", time.monotonic(), None
            for attempt in range(1, ATTEMPTS + 1):
                try:
                    text = backend.complete(SYSTEM, build_user_prompt(pantry, feedback=feedback))
                except GenerationUnavailable as exc:
                    self.stderr.write(str(exc))
                    return
                except GenerationError as exc:
                    feedback = str(exc)
                    continue
                try:
                    draft = validate_recipe(text, pantry)
                except InvalidRecipe as exc:
                    feedback = str(exc)
                    continue
                ok_at = attempt
                used = sum(1 for p in pantry if any(match_credit(p, n) > 0 for n, _ in draft.ingredients))
                uses.append(used / len(pantry))
                break
            times.append(time.monotonic() - started)
            first_ok += ok_at == 1
            final_ok += ok_at is not None
        if not done:
            self.stderr.write("No usable stored recipes to build pantries from.")
            return
        lines = [
            f"Generation benchmark: {done} pantries (60% of a stored recipe's ingredients), backend '{backend.name}', "
            f"model '{getattr(backend, 'model', 'n/a')}'.", "",
            "| Metric | Value |", "|---|---|",
            f"| Valid on first attempt | {first_ok / done:.0%} |",
            f"| Valid after one retry | {final_ok / done:.0%} |",
            f"| Pantry ingredients used (mean) | {statistics.mean(uses):.0%} |" if uses else "| Pantry ingredients used | n/a |",
            f"| Seconds per recipe (mean) | {statistics.mean(times):.1f} |",
        ]
        out = "\n".join(lines)
        self.stdout.write(out)
        if opts["markdown"]:
            with open(opts["markdown"], "w", encoding="utf-8") as fh:
                fh.write(out + "\n")
