"""Deterministic backend for UI work and tests: builds a plausible recipe from the pantry, no model needed."""
import json
import re

from .base import LLMBackend

_PANTRY_LINE = re.compile(r"^- (.+)$", re.M)


class FakeBackend(LLMBackend):
    name = "fake"

    def complete(self, system: str, user: str) -> str:
        pantry = _PANTRY_LINE.findall(user.split("</pantry>")[0])[:6] or ["rice"]
        meat = {"chicken", "beef", "fish", "pork", "lamb", "shrimp", "bacon", "sausage", "ham", "salmon"}
        if "vegetarian" in user:
            pantry = [p for p in pantry if not any(m in p for m in meat)] or ["rice"]
        return json.dumps({
            "name": f"Quick {pantry[0].title()} Skillet",
            "description": f"A simple one-pan dish built around {', '.join(pantry)}.",
            "minutes": 25,
            "ingredients": [{"name": p, "quantity": "1 portion"} for p in pantry] + [
                {"name": "olive oil", "quantity": "2 tbsp"}, {"name": "salt", "quantity": "1 tsp"}],
            "steps": [
                "Chop everything into bite-sized pieces.",
                "Heat the oil in a wide pan over medium heat.",
                f"Cook the {pantry[0]} for 8 minutes, stirring now and then.",
                "Add the remaining ingredients and cook until tender, about 10 minutes.",
                "Season with salt and serve hot.",
            ],
        })
