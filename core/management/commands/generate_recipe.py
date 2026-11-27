from django.core.management.base import BaseCommand, CommandError

from core.generation import GenerationError, GenerationUnavailable, generate_recipe


class Command(BaseCommand):
    help = "Write a recipe from ingredients with the configured LLM backend, e.g. generate_recipe 'chicken, rice, onion'."

    def add_arguments(self, parser):
        parser.add_argument("ingredients")
        parser.add_argument("--diet", choices=["veg", "nonveg"], default="")
        parser.add_argument("--max-minutes", type=int, default=None)

    def handle(self, *args, **opts):
        try:
            result = generate_recipe(opts["ingredients"], diet=opts["diet"], max_minutes=opts["max_minutes"])
        except (GenerationUnavailable, GenerationError) as exc:
            raise CommandError(str(exc)) from exc
        recipe = result.recipe
        self.stdout.write(f"{recipe.name}  ({recipe.minutes} min, {recipe.get_diet_display()})  "
                          f"[{result.seconds:.1f}s, {result.attempts} attempt(s), saved as #{recipe.pk}]")
        self.stdout.write(recipe.description)
        self.stdout.write("\nIngredients:")
        for line in recipe.ingredients_raw:
            self.stdout.write(f"  - {line}")
        self.stdout.write("\nMethod:")
        for i, step in enumerate(recipe.steps, 1):
            self.stdout.write(f"  {i}. {step}")
        if result.missing:
            self.stdout.write(f"\nNot in your pantry: {', '.join(result.missing)}")
