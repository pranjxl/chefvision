"""The ingredients the photo detector can recognize.

An open-vocabulary detector (OWLv2) scores image regions against text prompts, so it only "knows"
the ingredients we ask about. This list is limited to things that are recognizable in a photo:
fresh produce, proteins, dairy, grains and a few bottled items. Spices, flours, oils and other
jar-and-powder pantry items are not visible enough to detect; users type those (and the app can
assume common staples).

Each entry is "name" or "name|noun phrase". The name must match how recipes name the ingredient
(lowercase, singular; see core.ingredients.normalize_ingredient). The noun phrase is only used to
build the text prompt, e.g. "rice|rice grains" gives the prompt "a photo of rice grains".
Run `python manage.py check_vocabulary` to see how well this list lines up with your recipes.
"""
from dataclasses import dataclass

from core.ingredients import normalize_ingredient

_ENTRIES = """
# vegetables
tomato
onion
red onion
green onion|green onions
garlic|garlic bulbs
ginger|ginger root
potato
sweet potato
carrot
cucumber
bell pepper|a bell pepper
green bell pepper|a green bell pepper
red bell pepper|a red bell pepper
green chili|green chili peppers
red chili|red chili peppers
jalapeno pepper|a jalapeno pepper
broccoli
cauliflower
cabbage
spinach|spinach leaves
lettuce|a head of lettuce
kale|kale leaves
celery|celery stalks
zucchini
eggplant
okra
pea|green peas
corn|corn on the cob
mushroom|mushrooms
pumpkin
squash|a butternut squash
beet|beetroots
radish
turnip
leek
asparagus
green bean|green beans
artichoke
# herbs
parsley|fresh parsley
basil|basil leaves
mint|mint leaves
cilantro|fresh cilantro
rosemary|rosemary sprigs
thyme|thyme sprigs
dill|fresh dill
curry leaf|curry leaves
# fruit
apple
banana
orange
lemon
lime
strawberry|strawberries
blueberry|blueberries
grape|grapes
mango
pineapple
avocado
peach
pear
watermelon|a watermelon
coconut|a coconut
pomegranate
cherry|cherries
raspberry|raspberries
kiwi|a kiwi fruit
plum
# proteins
egg|eggs
chicken breast|raw chicken breasts
chicken thigh|raw chicken thighs
chicken|a whole raw chicken
ground beef|raw ground beef
steak|a raw beef steak
pork chop|raw pork chops
bacon|strips of bacon
sausage|sausages
ham|sliced ham
lamb|raw lamb meat
salmon|a raw salmon fillet
fish fillet|a raw white fish fillet
shrimp|raw shrimp
tofu|a block of tofu
paneer|cubes of paneer
# dairy
milk|a carton of milk
butter|a block of butter
cheese|a block of cheese
cheddar cheese|cheddar cheese
mozzarella cheese|mozzarella cheese
parmesan cheese|parmesan cheese
yogurt|a bowl of yogurt
cream|a carton of cream
sour cream|a tub of sour cream
cream cheese|cream cheese
# grains, legumes, nuts, bread
rice|uncooked rice grains
pasta|dry pasta
spaghetti|dry spaghetti
noodle|dry noodles
bread|a loaf of bread
tortilla|flour tortillas
oat|rolled oats
quinoa
lentil|dry lentils
chickpeas|chickpeas
kidney bean|kidney beans
black bean|black beans
peanut|peanuts
almond|almonds
cashew|cashews
walnut|walnuts
# bottled and canned
ketchup|a bottle of ketchup
mayonnaise|a jar of mayonnaise
mustard|a jar of mustard
soy sauce|a bottle of soy sauce
tomato sauce|a jar of tomato sauce
honey|a jar of honey
peanut butter|a jar of peanut butter
vinegar|a bottle of vinegar
hot sauce|a bottle of hot sauce
coconut milk|a can of coconut milk
chocolate|a chocolate bar
"""


@dataclass(frozen=True)
class VocabItem:
    name: str    # normalized ingredient name, used for matching against recipes
    noun: str    # how the thing looks in a photo, used to build the prompt

    @property
    def prompt(self) -> str:
        return f"a photo of {self.noun}"


def _parse(entries: str) -> tuple[VocabItem, ...]:
    items: list[VocabItem] = []
    seen: set[str] = set()
    for line in entries.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, noun = line.partition("|")
        name = normalize_ingredient(name)
        if not name or name in seen:
            continue
        seen.add(name)
        items.append(VocabItem(name=name, noun=noun.strip() or f"a {name}"))
    return tuple(items)


VOCABULARY: tuple[VocabItem, ...] = _parse(_ENTRIES)
VOCAB_NAMES = frozenset(item.name for item in VOCABULARY)
