"""Turn the model's raw text into a recipe we trust, or say exactly what is wrong with it.

A language model can produce well-formed JSON that is still unusable (invented ingredients,
a meat dish for a vegetarian, 90 minutes when you asked for 30). These checks catch that, and the
error message is fed back to the model on a retry.
"""
import json
import re

from core.ingredients import classify_diet, normalize_ingredient
from core.matching import is_staple, score_overlap

from .base import Draft, InvalidRecipe

MIN_COVERAGE = 0.5      # at least half of the non-staple ingredients must come from the pantry
MAX_EXTRAS = 3          # non-staple ingredients the user does not have
_SPACES = re.compile(r"\s+")
_JSON_OBJECT = re.compile(r"\{.*\}", re.S)
# Basic staples a step may use without the model listing them (it often forgets oil, salt and pepper).
_STAPLE_WORDS = {"salt": "to taste", "pepper": "to taste", "oil": "as needed", "water": "as needed",
                 "sugar": "as needed", "flour": "as needed"}


def _text(value, field: str, lo: int, hi: int) -> str:
    if not isinstance(value, str):
        raise InvalidRecipe(f'"{field}" must be text.')
    value = _SPACES.sub(" ", value).strip()
    if not lo <= len(value) <= hi:
        raise InvalidRecipe(f'"{field}" must be {lo}-{hi} characters long.')
    return value


def load_json(text: str) -> dict:
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        match = _JSON_OBJECT.search(text or "")
        try:
            data = json.loads(match.group(0)) if match else None
        except ValueError:
            data = None
    if not isinstance(data, dict):
        raise InvalidRecipe("The reply was not a JSON object.")
    return data


def validate_recipe(text: str, pantry: list[str], *, diet: str = "", max_minutes: int | None = None,
                    staples: bool = True) -> Draft:
    data = load_json(text)
    name = _text(data.get("name"), "name", 3, 90)
    description = _text(data.get("description", ""), "description", 0, 400)

    minutes = data.get("minutes")
    if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or not 1 <= minutes <= 480:
        raise InvalidRecipe('"minutes" must be a number between 1 and 480.')
    minutes = int(minutes)
    if max_minutes and minutes > max_minutes:
        raise InvalidRecipe(f"It takes {minutes} minutes but the limit is {max_minutes}.")

    raw_items = data.get("ingredients")
    if not isinstance(raw_items, list) or not 2 <= len(raw_items) <= 16:
        raise InvalidRecipe('"ingredients" must be a list of 2 to 16 items.')
    ingredients: list[tuple[str, str]] = []
    seen: set[str] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            raise InvalidRecipe('Each ingredient must be an object with "name" and "quantity".')
        ing = normalize_ingredient(_text(item.get("name"), "ingredient name", 1, 60))
        quantity = _text(item.get("quantity", ""), "quantity", 0, 40)
        if ing and ing not in seen:
            seen.add(ing)
            ingredients.append((ing, quantity))
    if len(ingredients) < 2:
        raise InvalidRecipe("Too few distinct ingredients.")

    steps = data.get("steps")
    if not isinstance(steps, list) or not 2 <= len(steps) <= 14:
        raise InvalidRecipe('"steps" must be a list of 2 to 14 steps.')
    steps = [_text(s, "step", 5, 500) for s in steps]

    step_words = set(re.findall(r"[a-z]+", " ".join(steps).lower()))
    listed_words = {w for n, _ in ingredients for w in n.split()}
    for word, quantity in _STAPLE_WORDS.items():
        if word in step_words and word not in listed_words:
            ingredients.append((word, quantity))

    names = [n for n, _ in ingredients]
    overlap = score_overlap(pantry, names, staples=staples)
    extras = [m for m in overlap.missing if not is_staple(m)]
    if not overlap.have:
        raise InvalidRecipe("It uses none of the pantry ingredients.")
    if overlap.coverage < MIN_COVERAGE or len(extras) > MAX_EXTRAS:
        raise InvalidRecipe(f"It needs too many ingredients that are not in the pantry ({', '.join(extras)}).")

    result_diet = classify_diet(names)
    if diet == "veg" and result_diet != "veg":
        raise InvalidRecipe("It is not vegetarian.")
    if diet == "nonveg" and result_diet != "nonveg":
        raise InvalidRecipe("It does not contain meat or fish.")

    return Draft(name=name, description=description, minutes=minutes, ingredients=ingredients, steps=steps,
                 diet=result_diet, have=overlap.have, missing=overlap.missing)
