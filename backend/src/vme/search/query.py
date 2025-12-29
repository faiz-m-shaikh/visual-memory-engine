"""Interpreting a text query: phrasing it for CLIP and spotting detectable objects."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from vme.vision.coco import COCO_LABELS
from vme.vision.vocabulary import ITEM_LABELS

# Everyday words for the detector's categories. Only near-synonyms belong here:
# "vehicle" or "furniture" would silently turn into one arbitrary category.
_SYNONYMS = {
    "person": "man woman boy girl child kid baby guy lady pedestrian people men women children",
    "bicycle": "bike cyclist",
    "car": "automobile",
    "motorcycle": "motorbike",
    "airplane": "aeroplane plane aircraft jet",
    "boat": "sailboat rowboat canoe kayak",
    "traffic light": "stoplight",
    "fire hydrant": "hydrant",
    "cat": "kitten",
    "dog": "puppy",
    "cow": "cattle",
    "backpack": "rucksack knapsack",
    "handbag": "purse",
    "tie": "necktie",
    "suitcase": "luggage",
    "sports ball": "ball football basketball",
    "skis": "ski",
    "wine glass": "wineglass",
    "cup": "mug",
    "donut": "doughnut",
    "couch": "sofa",
    "potted plant": "houseplant",
    "dining table": "table",
    "tv": "television monitor",
    "laptop": "notebook-computer macbook",
    "cell phone": "phone cellphone smartphone iphone",
    "refrigerator": "fridge",
    "teddy bear": "teddy",
    "hair drier": "hairdryer",
}

_IRREGULAR_PLURALS = {"knife": "knives", "person": "persons", "mouse": "mice"}

_COMMAND = re.compile(
    r"""^\s*(?:please\s+)?
    (?:(?:can\s+you\s+)?(?:find|show|search\s+for|look\s+for|get|give|display)\s+)?
    (?:me\s+)?(?:all\s+(?:of\s+)?|any\s+|some\s+|every\s+)?(?:the\s+|my\s+)?
    (?:(?:images?|pictures?|photos?|photographs?|pics?|videos?|clips?|frames?|shots?)\s+
       (?:that\s+(?:contain|have|show|include)s?|containing|including|showing|featuring
          |with|of|where\s+there(?:'s|\s+is|\s+are))\s+)?""",
    re.IGNORECASE | re.VERBOSE,
)


@dataclass(frozen=True, slots=True)
class TextQuery:
    original: str
    # What gets embedded, with the command phrasing removed.
    subject: str
    # Detector categories mentioned, in order of appearance.
    objects: tuple[str, ...]

    @property
    def prompt(self) -> str:
        """CLIP learned from captions, so a caption-shaped query retrieves better."""
        return f"a photo of {self.subject}"


def parse_query(text: str, labels: Sequence[str] = COCO_LABELS) -> TextQuery:
    """`labels` are the names the active detector can produce."""
    original = " ".join(text.split())
    subject = _COMMAND.sub("", original).strip(" .?!") or original
    return TextQuery(original, subject, recognize_objects(subject, labels))


def recognize_objects(text: str, labels: Sequence[str] = COCO_LABELS) -> tuple[str, ...]:
    """Greedy longest match against the lexicon, so "teddy bear" is not also a bear."""
    words = re.findall(r"[a-z]+(?:-[a-z]+)*", text.lower())
    lexicon = _LEXICONS[len(labels) == len(ITEM_LABELS)]
    longest = max(len(term.split()) for term in lexicon)
    found: dict[str, None] = {}
    position = 0
    while position < len(words):
        for length in range(min(longest, len(words) - position), 0, -1):
            label = lexicon.get(" ".join(words[position : position + length]))
            if label is not None:
                found[label] = None
                position += length
                break
        else:
            position += 1
    return tuple(found)


def _plural(term: str) -> str:
    if term in _IRREGULAR_PLURALS:
        return _IRREGULAR_PLURALS[term]
    if term.endswith(("s", "sh", "ch", "x")):
        return f"{term}es"
    if term.endswith("y") and term[-2] not in "aeiou":
        return f"{term[:-1]}ies"
    return f"{term}s"


def _build_lexicon(labels: Sequence[str]) -> dict[str, str]:
    lexicon = {label: label for label in labels}
    for label in labels:
        for term in (label, *_SYNONYMS.get(label, "").split()):
            term = term.replace("notebook-computer", "notebook computer")
            lexicon.setdefault(term, label)
            lexicon.setdefault(_plural(term), label)
    # Colors and fruit collide; in a visual query the color is far more common.
    del lexicon["orange"]
    return lexicon


# Indexed by whether the detector is the open-vocabulary one.
_LEXICONS = (_build_lexicon(COCO_LABELS), _build_lexicon(ITEM_LABELS))
