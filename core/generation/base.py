"""Shared types for recipe generation."""
from dataclasses import dataclass, field


class GenerationUnavailable(RuntimeError):
    """The language model can't be reached (Ollama not running, model not downloaded)."""


class GenerationError(RuntimeError):
    """The model answered, but not with a recipe we can use."""


class InvalidRecipe(ValueError):
    """The reply failed validation. The message is shown to the model on the retry."""


@dataclass
class Draft:
    """A validated recipe, not yet saved."""
    name: str
    description: str
    minutes: int
    ingredients: list[tuple[str, str]]   # (normalized name, quantity as written)
    steps: list[str]
    diet: str
    have: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    @property
    def lines(self) -> list[str]:
        return [f"{q} {n}".strip() for n, q in self.ingredients]


class LLMBackend:
    """Anything that turns a system + user prompt into the model's raw JSON text."""
    name = "base"

    def complete(self, system: str, user: str) -> str:
        raise NotImplementedError
