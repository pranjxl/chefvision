"""Turn a recipe into a text-to-image prompt."""
import re

from core.matching import is_staple

_CLEAN = re.compile(r"[^A-Za-z0-9 ,'&-]")
STYLE = "professional food photograph, plated dish on a table, natural window light, shallow depth of field, appetizing, sharp focus"


def build_image_prompt(name: str, ingredient_names: list[str], max_ingredients: int = 4) -> str:
    """e.g. 'Tomato Chicken Rice, made with chicken breast, tomato, rice, professional food photograph, ...'

    The recipe text comes from a language model, so keep only plain words. SDXL-Turbo ignores negative
    prompts (it runs without guidance), so everything we want is stated positively.
    """
    name = _CLEAN.sub("", name)[:80].strip() or "home-cooked dish"
    main = [n for n in ingredient_names if not is_staple(n)][:max_ingredients]
    main = [_CLEAN.sub("", n)[:40].strip() for n in main]
    made_with = f", made with {', '.join(m for m in main if m)}" if any(main) else ""
    return f"{name}{made_with}, {STYLE}"
