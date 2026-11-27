"""Precision / recall for ingredient detection (pure functions, no Django)."""
from dataclasses import dataclass

from core.matching import match_credit


@dataclass(frozen=True)
class Counts:
    correct_predictions: int   # predicted ingredients that match a true one
    predictions: int
    found_truths: int          # true ingredients that some prediction matches
    truths: int

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(
            self.correct_predictions + other.correct_predictions, self.predictions + other.predictions,
            self.found_truths + other.found_truths, self.truths + other.truths,
        )


EMPTY = Counts(0, 0, 0, 0)


def score_image(predicted: list[str], truth: list[str]) -> Counts:
    """Compare predicted and true ingredient names (both already normalized).

    Names match when one contains the other ("chicken" ~ "chicken breast"), the same rule the recipe
    matcher uses, so detection is judged by what it means for recipe ranking.
    """
    correct = sum(1 for p in predicted if any(match_credit(p, t) > 0 for t in truth))
    found = sum(1 for t in truth if any(match_credit(p, t) > 0 for p in predicted))
    return Counts(correct, len(predicted), found, len(truth))


def precision_recall_f1(c: Counts) -> tuple[float, float, float]:
    precision = c.correct_predictions / c.predictions if c.predictions else 0.0
    recall = c.found_truths / c.truths if c.truths else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1
