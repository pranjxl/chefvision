"""Template helpers: a food emoji and colour tone for recipes that have no photo."""
from django import template

register = template.Library()

# First keyword found in the recipe name wins, so order matters (specific before general).
_EMOJI = [
    (("cookie", "biscuit", "brownie"), "🍪"), (("cake", "cupcake", "muffin"), "🧁"), (("pie", "tart", "cobbler"), "🥧"),
    (("pizza",), "🍕"), (("burger", "sandwich", "wrap"), "🥪"), (("taco", "burrito", "quesadilla", "enchilada"), "🌮"),
    (("spaghetti", "pasta", "noodle", "lasagna", "macaroni", "penne", "ravioli"), "🍝"),
    (("soup", "stew", "chili", "chowder", "broth"), "🍲"), (("salad", "slaw"), "🥗"),
    (("shrimp", "prawn", "crab", "lobster"), "🦐"), (("salmon", "fish", "tuna", "cod", "tilapia"), "🐟"),
    (("chicken", "turkey", "wings", "drumstick"), "🍗"), (("steak", "beef", "pork", "ham", "lamb", "ribs", "bacon", "sausage", "meatball", "meatloaf"), "🥩"),
    (("egg", "omelet", "omelette", "frittata", "quiche"), "🍳"), (("rice", "risotto", "pilaf", "biryani"), "🍚"),
    (("potato", "fries", "mash"), "🥔"), (("bread", "toast", "bun", "roll", "biscuits"), "🍞"),
    (("corn",), "🌽"), (("mushroom",), "🍄"), (("tomato", "salsa"), "🍅"), (("pepper", "chili"), "🌶️"),
    (("apple", "pear"), "🍎"), (("banana",), "🍌"), (("lemon", "lime", "orange"), "🍋"), (("berry", "strawberry", "blueberry"), "🍓"),
    (("cheese", "dip", "spread", "fondue"), "🧀"), (("broccoli", "spinach", "kale", "zucchini", "cabbage", "veggie", "vegetable"), "🥦"),
    (("bean", "lentil", "chickpea", "hummus", "dal", "dhal"), "🥣"), (("nut", "almond", "peanut", "granola", "trail"), "🥜"),
    (("drink", "smoothie", "juice", "shake", "punch", "tea", "coffee", "cocktail"), "🥤"),
]
_TONES = ("t1", "t2", "t3", "t4", "t5", "t6")


@register.filter
def dish_emoji(recipe) -> str:
    name = (getattr(recipe, "name", "") or "").lower()
    for words, emoji in _EMOJI:
        if any(w in name for w in words):
            return emoji
    return "🍽️"


@register.filter
def dish_tone(recipe) -> str:
    """A stable colour per recipe (same recipe, same colour on every page)."""
    return _TONES[(getattr(recipe, "pk", None) or 0) % len(_TONES)]
