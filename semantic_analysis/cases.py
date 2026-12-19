from itertools import product
from typing import NamedTuple


SCENES = [
    ("red cup", "blue plate", "green bowl"),
    ("small bicycle", "red mailbox", "black suitcase"),
    ("brown cat", "wooden table", "striped rug"),
    ("silver teapot", "yellow book", "white tray"),
    ("green plant", "white window", "grey sofa"),
    ("brass key", "paper envelope", "red stamp"),
    ("green apple", "orange pumpkin", "brown basket"),
    ("white vase", "small lamp", "blue clock"),
    ("black pen", "pink notebook", "brown pencil"),
    ("yellow bus", "red car", "blue truck"),
    ("white rabbit", "green frog", "grey mouse"),
    ("red kite", "blue balloon", "white cloud"),
]
INVERSE = {"left": "right", "right": "left", "above": "below", "below": "above"}
WORDS = {d: f"to the {d} of" if d in ("left", "right") else d for d in INVERSE}
FORMS = ("plain", "inverse", "relative", "coord", "fragment", "lexical", "fronted")


class Case(NamedTuple):
    scene: tuple
    form: str
    text: str
    gold: set


def head(phrase):
    return phrase.split()[-1]


def canonical(a, direction, b):
    if direction in ("right", "below"):
        return b, INVERSE[direction], a
    return a, direction, b


# 七种句式共享同一组关系 / the wording changes, the reference triples stay fixed.
def template_cases():
    for index, (a, b, c) in enumerate(SCENES):
        for h, v in product(("left", "right"), ("above", "below")):
            horizontal, vertical = WORDS[h], WORDS[v]
            for attachment, noun in (("A", b), ("B", a)):
                gold = {
                    canonical(head(a), h, head(b)),
                    canonical(head(noun), v, head(c)),
                }
                plain = f"The {a} is {horizontal} the {b}. The {noun} is {vertical} the {c}."
                inverse = (
                    f"The {b} is {WORDS[INVERSE[h]]} the {a}. "
                    f"The {c} is {WORDS[INVERSE[v]]} the {noun}."
                )
                if attachment == "A":
                    relative = f"The {a} is {horizontal} the {b} that is {vertical} the {c}."
                    coord = f"The {b} is {WORDS[INVERSE[h]]} the {a} and {vertical} the {c}."
                    lexical = f"The {a} appears {horizontal} the {b} that appears {vertical} the {c}."
                else:
                    relative = f"The {a} that is {vertical} the {c} is {horizontal} the {b}."
                    coord = f"The {a} is {horizontal} the {b} and {vertical} the {c}."
                    lexical = f"The {a} that appears {vertical} the {c} appears {horizontal} the {b}."
                fragment = f"The {a} {horizontal} the {b}. The {noun} {vertical} the {c}."
                fronted = (
                    f"{horizontal.capitalize()} the {b} is the {a}. "
                    f"{vertical.capitalize()} the {c} is the {noun}."
                )
                scene = index, h, v, attachment
                for form, text in zip(FORMS, (plain, inverse, relative, coord, fragment, lexical, fronted)):
                    yield Case(scene, form, text, gold)


# 单独编写的改写对照 / these pairs are scored outside the template set.
PARAPHRASES = [
    ("cup left plate | plate above bowl",
     "A red cup sits to the left of a blue plate, and a green bowl rests below the plate.",
     "Place the blue plate above the green bowl with the red cup to the left of the plate."),
    ("bicycle left mailbox | suitcase above bicycle",
     "A small bicycle parked below a black suitcase stands to the left of a red mailbox.",
     "Draw a bicycle below a suitcase, then put the mailbox to the right of the bicycle."),
    ("table left cat | cat above rug",
     "A brown cat, just above a striped rug, sits to the right of a wooden table.",
     "Move the table to the left of the cat. Keep the rug below the cat."),
    ("teapot left book | tray above book",
     "The yellow book lies below a white tray and to the right of a silver teapot.",
     "To the right of the silver teapot and below the white tray lies a yellow book."),
    ("plant left window | window above sofa",
     "The window above the grey sofa is to the right of a green plant.",
     "The green plant belongs to the left of the window. The sofa belongs below the window."),
    ("key left envelope | stamp above key",
     "The brass key lies just below a red stamp and to the left of a paper envelope.",
     "The envelope goes on the right of the key, the stamp above the key."),
    ("basket left pumpkin | apple above pumpkin",
     "Keep the pumpkin below the apple and to the right of the basket.",
     "The basket sits on the left of the pumpkin. A green apple hangs above the pumpkin."),
    ("lamp left vase | lamp above clock",
     "Above the clock stands a lamp, with a white vase to the right of the lamp.",
     "Put a lamp to the left of a white vase. Place a clock below the lamp."),
    ("notebook left pencil | pen above notebook",
     "The notebook, which lies below a black pen, sits on the left of a brown pencil.",
     "A pencil lies on the right of a notebook. Just above the notebook lies a pen."),
    ("bus left car | truck above car",
     "The car appears on the right of the bus. The truck appears above the car.",
     "The truck goes above the car, and the bus goes on the left of the car."),
    ("frog left rabbit | rabbit above mouse",
     "The white rabbit sits above the grey mouse, while the green frog sits to the left of the rabbit.",
     "Place a rabbit on the right of a frog and a mouse below the rabbit."),
    ("kite left balloon | cloud above kite",
     "The red kite floats below the cloud and to the left of the blue balloon.",
     "The balloon should be on the right of the kite. The cloud should be above the kite."),
]


def paraphrase_cases():
    for index, (reference, first, second) in enumerate(PARAPHRASES):
        gold = {tuple(relation.split()) for relation in reference.split(" | ")}
        for text in (first, second):
            yield Case((index,), "paraphrase", text, gold)
