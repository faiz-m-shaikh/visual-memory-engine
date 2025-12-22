"""Names the open-vocabulary detector can give to what it finds.

Each entry is `label` or `label|wording`, where the wording is what the model is shown
when the plain label is ambiguous ("mouse" alone looks for the animal). Every COCO
label is included, so searches and filters behave the same with either detector. A label
may appear more than once, with different wordings for things that vary in looks.

There is deliberately no plain "toy" or "tool": a vague word fits everything a little and
would win over the specific one.
"""

from dataclasses import dataclass

PROMPT = "a photo of a {}"

_BY_CATEGORY = {
    "Electronics": """laptop|laptop computer; monitor|computer monitor; tv|flat screen television;
        desktop computer|desktop computer tower; tablet|tablet computer; tablet case|tablet in a
        folio case; stylus|white stylus pen for a tablet; cell phone; phone case; keyboard|computer
        keyboard; mouse|computer mouse; mousepad; monitor stand; laptop stand; docking station;
        usb hub; usb drive|usb flash drive; hard drive|external hard drive; memory card|sd card;
        router|wifi router; modem; webcam; microphone; headphones; earbuds; earbuds case;
        speaker; soundbar; game console; game controller; vr headset; camera; camera lens; tripod;
        drone; printer; scanner; projector; remote|remote control; smart watch; fitness tracker;
        e-reader; calculator; radio; record player; vinyl record; dvd; clock; alarm clock;
        smart speaker; security camera; circuit board; graphics card; computer fan""",
    "Power and cables": """charger|white usb wall charger; laptop charger|laptop power adapter
        brick;
        power bank|portable battery power bank; power bank|magnetic
        wireless power bank for a phone; wireless charger|wireless charging pad;
        cable|coiled charging cable; power strip; extension cord; battery; plug adapter""",
    "Furniture": """desk; dining table; coffee table; side table; nightstand; chair;
        office chair; stool; bench; couch; armchair; bed; mattress; dresser; drawer; cabinet;
        wardrobe; bookshelf; shelf; tv stand; shoe rack; coat rack; ottoman; crib; desk mat|leather
        desk mat; filing cabinet""",
    "Decor": """globe|world globe on a stand; picture frame|framed photo in a picture frame;
        painting;
        poster; mirror; vase; candle; candle holder; potted plant; artificial flower; lamp; floor
        lamp; desk lamp; string lights; ceiling light; ceiling fan; curtain; window blind; rug;
        pillow; blanket; figurine; statue; trophy; medal; snow globe; music box; ornament;
        ferris wheel model|miniature gold ferris wheel; architectural model|miniature building
        model; hourglass; photo album; wreath; basket; flag; keychain""",
    "Toys and hobbies": """toy car|toy car; toy truck; toy airplane; toy train; lego set|lego
        building
        set; building blocks; teddy bear; stuffed animal; doll; action figure; puzzle; board game;
        playing cards; dice; chess set; rubik's cube; toy robot; guitar; piano; violin; drum;
        ukulele; sports ball|ball; frisbee; kite; paint set; paintbrush; sewing machine; yarn""",
    "Office": """book; notebook|paper notebook; binder; folder; paper|sheet of paper; envelope;
        business card; sticky notes|pad of sticky notes; calendar; whiteboard; pen; pencil; marker;
        highlighter; pencil case; pen holder|pen holder cup; eraser; ruler; scissors; stapler;
        tape dispenser; roll of tape; paper clip; hole punch; glue; magazine; newspaper; clipboard;
        desk organizer; card|small plastic card; id badge; stamp""",
    "Kitchen": """bottle; water bottle; wine bottle; cup; mug; wine glass; glass|drinking glass;
        tumbler|insulated tumbler; thermos; plate; bowl; fork; knife; spoon; chopsticks; cutting
        board; frying pan; pot|cooking pot; kettle; teapot; coffee maker; blender; toaster; toaster
        oven; microwave; oven; stove; refrigerator; dishwasher; rice cooker; air fryer; stand mixer;
        food container; jar; can|drink can; pitcher; tray; napkin; paper towel; dish soap; sponge;
        dish rack; spice jar; measuring cup; can opener; whisk; spatula; ladle; water filter; sink;
        trash can; recycling bin; lunch box; oven mitt; apron""",
    "Food": """banana; apple; orange|orange fruit; lemon; tomato; avocado; onion; potato; broccoli;
        carrot; sandwich; hot dog; pizza; donut; cake; cookie; bread; egg; cereal box; snack bag;
        candy; chocolate bar; fruit bowl""",
    "Clothing and bags": """shoe; sneaker; boot; sandal; slipper; hat; baseball cap; jacket; coat;
        sweater; hoodie; shirt; dress; pants; jeans; shorts; sock; glove; scarf; tie|necktie; belt;
        sunglasses; glasses|eyeglasses; watch|wrist watch; ring; necklace; bracelet; earring;
        jewelry box; wallet; purse; handbag; backpack; suitcase; duffel bag; tote bag; laptop bag;
        umbrella; clothes hanger; laundry basket; keys|bunch of keys""",
    "Bathroom and health": """toilet; bathtub; shower head; towel; toilet paper; tissue box;
        toothbrush; toothpaste; soap; soap dispenser; shampoo bottle; lotion bottle; hand sanitizer;
        perfume bottle; makeup; lipstick; hairbrush; comb; hair drier; razor; cotton swabs;
        pill bottle; first aid kit; face mask; thermometer; weighing scale; medicine box""",
    "Tools and cleaning": """hammer; screwdriver; wrench; pliers; power drill; saw; tape measure;
        toolbox; flashlight; ladder; screw; paint can; fire extinguisher; vacuum cleaner; broom;
        mop; bucket; spray bottle; cleaning cloth|cloth laid flat; iron|clothes iron; ironing board;
        washing machine; dryer|clothes dryer; fan|electric fan; space heater; air conditioner; air
        purifier; humidifier; box|cardboard box; plastic bin; plastic bag; shopping bag; lock;
        light switch|light switch on the wall; power outlet|electrical wall outlet; thermostat;
        smoke detector""",
    "Sports and outdoors": """bicycle; bicycle helmet; skateboard; scooter|kick scooter; skis;
        snowboard; surfboard; tennis racket; baseball bat; baseball glove; golf club; dumbbell;
        kettlebell; yoga mat; treadmill; exercise bike; tent; sleeping bag; cooler; helmet;
        binoculars; fishing rod; garden hose; shovel; grill|barbecue grill; stroller; car seat""",
    "People and animals": """person; dog; cat; bird; fish; horse; sheep; cow; elephant; bear; zebra;
        giraffe; rabbit; hamster; dog bed; pet bowl; bird cage; fish tank""",
    "Vehicles and street": """car|car on a street; motorcycle; airplane; bus; train; truck; boat;
        traffic light; fire hydrant; stop sign; parking meter""",
    # Recognized so that they are not mistaken for something else, then dropped:
    # nobody is looking for "a wall" or for one button of a remote. Nothing here may resemble
    # furniture: "corner of a table" once swallowed whole tables with all that stood on them.
    "": """wall; floor; ceiling; window; door; door handle; drawer handle; hinge; button; logo;
        text on a surface; label or sticker; shadow; reflection;
        wheel;  blurry background; hole; seam or stitching; hand; face""",
}


@dataclass(frozen=True, slots=True)
class Entry:
    label: str
    wording: str
    category: str

    @property
    def prompt(self) -> str:
        return PROMPT.format(self.wording)

    @property
    def is_item(self) -> bool:
        return bool(self.category)


def _parse(category: str, names: str) -> list[Entry]:
    entries = []
    for text in names.split(";"):
        label, _, wording = " ".join(text.split()).partition("|")
        entries.append(Entry(label, wording or label, category))
    return entries


VOCABULARY = tuple(entry for name, text in _BY_CATEGORY.items() for entry in _parse(name, text))
ITEM_LABELS = tuple(dict.fromkeys(entry.label for entry in VOCABULARY if entry.is_item))
CATEGORY_OF = {entry.label: entry.category for entry in VOCABULARY if entry.is_item}
CATEGORIES = tuple(name for name in _BY_CATEGORY if name)
OTHER_CATEGORY = "Other"

# Flat things that show other things. A person inside one is a picture, not a person.
DEPICTIONS = frozenset(
    (
        *("laptop", "monitor", "tv", "tablet", "cell phone", "e-reader", "mirror"),
        *("picture frame", "painting", "poster", "photo album", "magazine", "newspaper"),
        "calendar",
    )
)
LIVING = frozenset(e.label for e in VOCABULARY if e.category == "People and animals")
