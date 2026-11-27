from django.core.management.base import BaseCommand
from django.db.models import Count

from core.detection.vocabulary import VOCABULARY
from core.matching import is_staple, match_credit
from core.models import Ingredient, RecipeIngredient


class Command(BaseCommand):
    help = "Check how well the photo-detector vocabulary lines up with the ingredients in your recipes."

    def add_arguments(self, parser):
        parser.add_argument("--top", type=int, default=40, help="How many frequent unmatched ingredients to list.")

    def handle(self, *args, top, **options):
        counts = {
            row["id"]: (row["name"], row["n"])
            for row in Ingredient.objects.annotate(n=Count("recipe_ingredients")).values("id", "name", "n")
        }
        if not counts:
            self.stdout.write("No ingredients in the database. Run import_recipes first.")
            return

        strict_ids: set[int] = set()
        loose_ids: set[int] = set()
        dead, rare = [], []
        for item in VOCABULARY:
            matched = [pk for pk, (name, _) in counts.items() if match_credit(item.name, name) > 0]
            exact = [pk for pk in matched if match_credit(item.name, counts[pk][0]) == 1.0]
            strict_ids.update(exact)
            loose_ids.update(matched)
            recipes = RecipeIngredient.objects.filter(ingredient_id__in=matched).values("recipe_id").distinct().count()
            if recipes == 0:
                dead.append(item.name)
            elif recipes < 5:
                rare.append(f"{item.name} ({recipes})")

        total = sum(n for _, n in counts.values())
        non_staple = {pk: v for pk, v in counts.items() if not is_staple(v[0])}
        denominator = sum(n for _, n in non_staple.values()) or 1
        exact_cover = sum(non_staple[pk][1] for pk in strict_ids if pk in non_staple) / denominator
        loose_cover = sum(non_staple[pk][1] for pk in loose_ids if pk in non_staple) / denominator

        self.stdout.write(f"Vocabulary: {len(VOCABULARY)} detectable ingredients; recipes mention {total} ingredient lines.")
        self.stdout.write(f"  Share of non-staple ingredient mentions the vocabulary can express: "
                          f"{exact_cover:.0%} exactly, {loose_cover:.0%} including close matches")
        self.stdout.write(f"  Vocabulary items that no recipe uses ({len(dead)}): {', '.join(dead) or 'none'}")
        self.stdout.write(f"  Used by fewer than 5 recipes ({len(rare)}): {', '.join(rare) or 'none'}")

        missing = sorted(
            ((n, name) for pk, (name, n) in non_staple.items() if pk not in loose_ids), reverse=True,
        )[:top]
        self.stdout.write(f"\nMost common recipe ingredients the detector cannot recognise (top {len(missing)}):")
        for n, name in missing:
            self.stdout.write(f"  {n:>5}  {name}")
        self.stdout.write("\nAdd the visible ones to core/detection/vocabulary.py (pantry items like spices and sauces are better typed).")
