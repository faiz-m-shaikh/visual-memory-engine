"""The rooms in the sample films, and how the camera moves through them.

Lengths are meters. Things stand on a surface at (x, y), measured from its middle: x to
the right, y away from the camera. `turn` is in degrees. Everything is CC0, from
polyhaven.com.
"""

import random
from dataclasses import dataclass, field

FPS = 24
SECONDS = 5
SIZE = (1280, 720)


@dataclass(frozen=True)
class Thing:
    model: str
    x: float
    y: float
    turn: float = 0
    scale: float = 1
    # What a person would call it; accepted answers when measuring the detector.
    names: tuple[str, ...] = ()
    # Only these parts of a model that comes as a set.
    parts: tuple[str, ...] = ()


@dataclass(frozen=True)
class Room:
    surface: Thing
    things: tuple[Thing, ...]
    wall: str
    floor: str
    # Camera positions and what it looks at, relative to the middle of the surface.
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    look_start: tuple[float, float, float]
    look_end: tuple[float, float, float]
    beside: tuple[Thing, ...] = field(default=())
    on_wall: tuple[tuple[str, float, float], ...] = field(default=())
    seconds: float = SECONDS
    # For scattered rooms: seeds where things land, and where the daylight comes from.
    seed: int | None = None


CAMERA = ("camera",)
GLASSES = ("glasses", "sunglasses")
PLANT = ("potted plant",)
VASE = ("vase",)

_DESK = Thing("wooden_table_02", 0, 0, scale=1.15, names=("desk", "dining table"))
_ALWAYS = (
    Thing("industrial_pipe_lamp", -0.52, 0.12, 25, names=("desk lamp", "lamp")),
    Thing("standing_picture_frame_01", -0.2, 0.17, -78, 0.8, names=("picture frame",)),
    Thing("potted_plant_04", 0.56, 0.16, names=PLANT),
    Thing("binder_notebook", -0.05, -0.1, -8, names=("notebook", "book", "wallet", "binder")),
    Thing("ceramic_vase_02", 0.36, 0.2, scale=0.75, names=VASE),
)
_DESK_WALK = {
    "surface": _DESK,
    "wall": "beige_wall_001",
    "floor": "herringbone_parquet",
    "start": (-0.42, -0.86, 0.42),
    "end": (0.4, -0.82, 0.38),
    "look_start": (-0.34, 0.06, 0.07),
    "look_end": (0.34, 0.06, 0.07),
}

ROOMS = {
    "desk-1": Room(
        things=(
            *_ALWAYS,
            Thing("Camera_01", 0.24, -0.06, -24, names=CAMERA),
            Thing("round_spectacles", -0.34, -0.14, 28, names=GLASSES),
        ),
        **_DESK_WALK,
    ),
    "desk-2": Room(
        things=(
            *_ALWAYS,
            Thing("plastic_thermos", 0.2, 0.02, 30, 0.85, names=("thermos", "water bottle")),
            Thing("vintage_binocular", -0.42, -0.2, 35, 0.8, names=("binoculars",)),
        ),
        **_DESK_WALK,
    ),
    "living-room": Room(
        surface=Thing("modern_wooden_cabinet", 0, 0, names=("tv stand", "cabinet", "dresser")),
        things=(
            Thing("mantel_clock_01", -0.05, 0.02, 0, names=("clock",)),
            Thing("marble_bust_01", -0.5, 0.02, 20, 0.9, names=("statue", "figurine")),
            Thing("ceramic_vase_01", 0.42, 0.04, names=VASE),
            Thing("brass_candleholders", 0.76, 0, 0, names=("candle holder", "candle")),
            Thing("chess_set", -0.92, 0, 8, 0.7, names=("chess set", "board game")),
        ),
        wall="painted_plaster_wall",
        floor="herringbone_parquet",
        start=(-0.78, -1.45, 0.42),
        end=(0.62, -1.4, 0.38),
        look_start=(-0.6, 0, 0.06),
        look_end=(0.5, 0, 0.1),
        beside=(Thing("potted_plant_02", 1.4, 0, scale=1.1, names=PLANT),),
        on_wall=(("fancy_picture_frame_01", 0.1, 0.62),),
    ),
    "hallway": Room(
        surface=Thing("side_table_01", 0, 0, scale=1.1, names=("side table", "coffee table")),
        things=(
            Thing("Camera_01", -0.1, -0.02, 20, names=CAMERA),
            Thing("round_spectacles", 0.13, -0.1, -18, names=GLASSES),
            Thing("jug_01", 0.14, 0.14, 40, 0.9, names=("pitcher", "vase", "mug")),
        ),
        wall="beige_wall_001",
        floor="herringbone_parquet",
        start=(0.1, -0.82, 0.42),
        end=(0.1, -0.82, 0.42),
        look_start=(0.03, 0, 0.03),
        look_end=(0.03, 0, 0.03),
        beside=(Thing("wicker_basket_01", 0.62, -0.05, 10, names=("basket",)),),
        seconds=0,
    ),
}

ROOMS["kitchen"] = Room(
    surface=Thing("WoodenTable_03", 0, 0, names=("dresser", "cabinet", "side table")),
    things=(
        Thing("brass_pot_01", -0.42, 0.08, 10, 0.9, names=("pot",)),
        Thing("wine_bottles_01", 0.42, 0.13, 0, 0.9, names=("wine bottle", "bottle")),
        Thing("wooden_bowl_01", 0.12, -0.02, 20, 0.62, names=("bowl",)),
        Thing("croissant", -0.16, -0.12, 25, names=("bread",)),
        Thing("lemon", -0.02, -0.16, 40, names=("lemon",)),
        Thing("food_avocado_01", 0.34, -0.14, 60, names=("avocado",)),
        Thing("vintage_electric_kettle", -0.12, 0.09, -35, 0.85, names=("kettle", "teapot")),
    ),
    wall="grey_plaster_03",
    floor="herringbone_parquet",
    start=(-0.46, -0.98, 0.36),
    end=(0.42, -0.92, 0.32),
    look_start=(-0.32, 0, 0.09),
    look_end=(0.3, 0, 0.1),
    seconds=4,
)
ROOMS["workshop"] = Room(
    surface=Thing("painted_wooden_table", 0, 0, names=("desk", "dining table", "bench")),
    things=(
        Thing("metal_tool_chest", 0.52, 0.1, -12, 0.75, names=("toolbox",)),
        Thing("Drill_01", 0.02, 0.0, 28, names=("power drill",)),
        Thing("hand_plane_no4", -0.42, -0.04, 35),
        Thing("measuring_tape_01", -0.17, -0.16, 30, names=("tape measure",)),
        Thing("pliers", 0.2, -0.17, 60, names=("pliers",)),
        Thing("spray_paint_bottles", -0.18, 0.14, 0, names=("spray bottle", "paint can")),
        Thing("small_oil_can_01", -0.66, 0.12, 20),
    ),
    wall="brick_wall_001",
    floor="herringbone_parquet",
    start=(-0.5, -0.95, 0.42),
    end=(0.42, -0.9, 0.38),
    look_start=(-0.38, 0, 0.06),
    look_end=(0.34, 0, 0.07),
    seconds=4,
)


# --- the benchmark --------------------------------------------------------------

BENCHMARK_SIZE = 40
_THINGS_EACH = 8

# Household objects of very different size, material and shape.
POOL = (
    Thing("Camera_01", 0, 0, names=CAMERA),
    Thing("vintage_video_camera", 0, 0, names=("camera",)),
    Thing("round_spectacles", 0, 0, names=GLASSES),
    Thing("binoculars", 0, 0, names=("binoculars",)),
    Thing("alarm_clock_01", 0, 0, names=("alarm clock", "clock")),
    Thing("mantel_clock_01", 0, 0, names=("clock", "alarm clock")),
    Thing("vintage_pocket_watch", 0, 0, names=("watch", "clock")),
    Thing("industrial_pipe_lamp", 0, 0, names=("desk lamp", "lamp")),
    Thing("potted_plant_04", 0, 0, names=PLANT),
    Thing("potted_plant_01", 0, 0, names=PLANT),
    Thing("ceramic_vase_01", 0, 0, scale=0.8, names=VASE),
    Thing("ceramic_vase_02", 0, 0, scale=0.75, names=VASE),
    Thing("brass_vase_03", 0, 0, names=VASE),
    Thing("jug_01", 0, 0, names=("pitcher", "vase", "mug")),
    Thing("plastic_thermos", 0, 0, scale=0.85, names=("thermos", "water bottle")),
    Thing("vintage_electric_kettle", 0, 0, names=("kettle", "teapot")),
    Thing("wooden_bowl_01", 0, 0, scale=0.7, names=("bowl",)),
    Thing("wicker_basket_01", 0, 0, scale=0.7, names=("basket", "laundry basket")),
    Thing("standing_picture_frame_01", 0, 0, scale=0.8, names=("picture frame",)),
    Thing("marble_bust_01", 0, 0, scale=0.7, names=("statue", "figurine")),
    Thing("horse_statue_01", 0, 0, names=("statue", "figurine", "horse")),
    Thing("wooden_candlestick", 0, 0, names=("candle holder", "candle")),
    Thing("gamepad", 0, 0, names=("game controller",)),
    Thing("cassette_player", 0, 0, names=("radio",)),
    Thing("Ukulele_01", 0, 0, scale=0.7, names=("ukulele", "guitar")),
    Thing("measuring_tape_01", 0, 0, names=("tape measure",)),
    Thing("screwdriver", 0, 0, names=("screwdriver",)),
    Thing("baseball_01", 0, 0, names=("sports ball",)),
    Thing("food_apple_01", 0, 0, names=("apple",)),
    Thing("croissant", 0, 0, names=("bread",)),
)
_WALLS = ("beige_wall_001", "painted_plaster_wall", "grey_plaster_03")


def scattered(seed: int) -> Room:
    """Random things in random places, under random light."""
    dice = random.Random(seed)
    side = dice.uniform(-0.3, 0.3)
    eye = (side, -dice.uniform(0.85, 1.1), dice.uniform(0.35, 0.65))
    look = (side * 0.4, 0.0, 0.06)
    return Room(
        surface=_DESK,
        things=tuple(dice.sample(POOL, _THINGS_EACH)),
        wall=dice.choice(_WALLS),
        floor="herringbone_parquet",
        start=eye,
        end=eye,
        look_start=look,
        look_end=look,
        seconds=0,
        seed=seed,
    )


def find_room(name: str) -> Room:
    prefix, _, number = name.partition("random-")
    return ROOMS[name] if prefix else scattered(int(number))


BENCHMARK = tuple(f"random-{seed}" for seed in range(BENCHMARK_SIZE))
