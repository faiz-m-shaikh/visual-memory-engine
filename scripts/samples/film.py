"""Render a sample room with Blender's path tracer, along with exact ground truth.

    blender -b -P scripts/samples/film.py -- <assets> <output> <room>...

`benchmark` stands for all the rooms with randomly scattered things.

Besides each picture, this writes which object every pixel belongs to. Nothing has to be
labeled by hand, and `evaluate.py` can say exactly what the detector and tracker missed.
"""

import json
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector, noise

sys.path.insert(0, str(Path(__file__).parent))
from rooms import BENCHMARK, FPS, SIZE, Room, Thing, find_room

# With the denoiser, more makes no visible difference at this size.
SAMPLES = 16
FOCAL_MM = 27  # Like the main camera of a phone.
APERTURE = 3.2

arguments = sys.argv[sys.argv.index("--") + 1 :]
assets, output = Path(arguments[0]), Path(arguments[1])


def prepare_renderer(scene: bpy.types.Scene, room: Room) -> None:
    scene.render.engine = "CYCLES"
    preferences = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            preferences.compute_device_type = kind
        except TypeError:
            continue
        preferences.get_devices()
        scene.cycles.device = "GPU"
        break
    for device in preferences.devices:
        device.use = device.type != "CPU"
    scene.cycles.samples = SAMPLES
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_use_gpu = True
    scene.cycles.max_bounces = 5
    scene.cycles.sample_clamp_indirect = 4
    scene.cycles.caustics_reflective = scene.cycles.caustics_refractive = False
    scene.render.use_persistent_data = True
    scene.render.resolution_x, scene.render.resolution_y = SIZE
    scene.render.fps = FPS
    scene.render.use_motion_blur = room.seconds > 0
    scene.render.motion_blur_shutter = 0.35
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.25


def load(thing: Thing, floor: float, number: int, turn: float = 0) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(assets / thing.model / f"{thing.model}.gltf"))
    parts = [part for part in bpy.data.objects if part not in before]
    holder = bpy.data.objects.new(f"{thing.model}_{number}", None)
    bpy.context.scene.collection.objects.link(holder)
    for part in parts:
        if part.parent is None:
            part.parent = holder
        part.pass_index = number
        clear_glass(part, thing)
    holder.scale = (thing.scale,) * 3
    holder.rotation_euler = Euler((0, 0, math.radians(thing.turn + turn)))
    low, high = bounds(parts)
    middle = (low + high) / 2
    holder.location = (thing.x - middle.x, thing.y - middle.y, floor - low.z)
    return parts


def clear_glass(part: bpy.types.Object, thing: Thing) -> None:
    """The glass over a picture imports as black; make it a faint reflection instead."""
    for slot in part.material_slots:
        if slot.material and "glass" in slot.material.name.lower() and "frame" in thing.model:
            shader = slot.material.node_tree.nodes["Principled BSDF"]
            for link in list(slot.material.node_tree.links):
                if link.to_node == shader:
                    slot.material.node_tree.links.remove(link)
            shader.inputs["Base Color"].default_value = (1, 1, 1, 1)
            shader.inputs["Alpha"].default_value = 0.07
            shader.inputs["Roughness"].default_value = 0.03
            shader.inputs["Transmission Weight"].default_value = 0


def bounds(parts: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    bpy.context.view_layer.update()
    corners = [
        part.matrix_world @ Vector(corner)
        for part in parts
        if part.type == "MESH"
        for corner in part.bound_box
    ]
    return (
        Vector(min(c[i] for c in corners) for i in range(3)),
        Vector(max(c[i] for c in corners) for i in range(3)),
    )


def plane(surface: str, size: tuple[float, float], repeat: float) -> bpy.types.Object:
    """A wall or floor with color, roughness and relief from photographs."""
    bpy.ops.mesh.primitive_plane_add(size=1)
    made = bpy.context.object
    made.scale = (*size, 1)
    material = bpy.data.materials.new(surface)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = nodes["Principled BSDF"]
    place = nodes.new("ShaderNodeMapping")
    place.inputs["Scale"].default_value = (size[0] / repeat, size[1] / repeat, 1)
    links.new(nodes.new("ShaderNodeTexCoord").outputs["UV"], place.inputs["Vector"])

    def picture(kind: str) -> bpy.types.Node:
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(assets / surface / f"{kind}.jpg"))
        if kind != "color":
            node.image.colorspace_settings.name = "Non-Color"
        links.new(place.outputs["Vector"], node.inputs["Vector"])
        return node

    links.new(picture("color").outputs["Color"], shader.inputs["Base Color"])
    links.new(picture("rough").outputs["Color"], shader.inputs["Roughness"])
    relief = nodes.new("ShaderNodeNormalMap")
    links.new(picture("normal").outputs["Color"], relief.inputs["Color"])
    links.new(relief.outputs["Normal"], shader.inputs["Normal"])
    made.data.materials.append(material)
    return made


def scatter(room: Room, top: float, known: dict[int, Thing]) -> None:
    """Drop things onto the table at random, without letting them touch."""
    dice = random.Random(room.seed)
    taken: list[tuple[Vector, Vector]] = []
    for thing in room.things:
        number = max(known) + 1
        parts = load(thing, top, number, turn=dice.uniform(-50, 50))
        low, high = bounds(parts)
        holder = bpy.data.objects[f"{thing.model}_{number}"]
        for _ in range(200):
            shift = Vector((dice.uniform(-0.55, 0.55), dice.uniform(-0.28, 0.24), 0))
            free = all(
                low.x + shift.x > other_high.x + 0.015
                or high.x + shift.x < other_low.x - 0.015
                or low.y + shift.y > other_high.y + 0.015
                or high.y + shift.y < other_low.y - 0.015
                for other_low, other_high in taken
            )
            if free:
                holder.location += shift
                taken.append((low + shift, high + shift))
                known[number] = thing
                break
        else:
            for part in [*parts, holder]:
                bpy.data.objects.remove(part)


def build(room: Room) -> tuple[float, dict[int, Thing]]:
    known = {1: room.surface}
    low, high = bounds(load(room.surface, 0, 1))
    top, back = high.z, high.y
    if room.seed is None:
        for thing in room.things:
            known[len(known) + 1] = thing
            load(thing, top, len(known))
    else:
        scatter(room, top, known)
    for thing in room.beside:
        known[len(known) + 1] = thing
        load(thing, 0, len(known))
    wall_y = back + 0.05
    for model, x, above in room.on_wall:
        thing = Thing(model, 0, 0, names=("painting", "picture frame"))
        known[len(known) + 1] = thing
        parts = load(thing, 0, len(known))
        low, high = bounds(parts)
        holder = bpy.data.objects[f"{model}_{len(known)}"]
        holder.location += Vector((x, wall_y - high.y - 0.004, top + above - (low.z + high.z) / 2))
    plane(room.floor, (7, 6), 1.6).location = (0, wall_y - 3, 0)
    wall = plane(room.wall, (7, 3), 2.2)
    wall.rotation_euler = (math.radians(90), 0, 0)
    wall.location = (0, wall_y, 1.5)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, wall_y - 0.008, 0.06))
    bpy.context.object.scale = (7, 0.016, 0.12)
    white = bpy.data.materials.new("skirting")
    white.use_nodes = True
    white.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (
        0.8,
        0.79,
        0.76,
        1,
    )
    bpy.context.object.data.materials.append(white)
    return top, known


def light_room(scene: bpy.types.Scene, room: Room, top: float) -> None:
    """Daylight from a window on the left, and the rest of the house as fill."""
    world = bpy.data.worlds.new("house")
    scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    surroundings = nodes.new("ShaderNodeTexEnvironment")
    surroundings.image = bpy.data.images.load(str(assets / "light.hdr"))
    links.new(surroundings.outputs["Color"], nodes["Background"].inputs["Color"])
    nodes["Background"].inputs["Strength"].default_value = 0.36

    dice = random.Random(room.seed)
    side = -1 if room.seed is None else dice.choice((-1, 1))
    strength = 1 if room.seed is None else dice.uniform(0.5, 1.6)
    # Panes with bars between them, which is what makes daylight look like a window.
    for column in range(2):
        for row in range(3):
            bpy.ops.object.light_add(type="AREA")
            pane = bpy.context.object
            pane.data.shape = "RECTANGLE"
            pane.data.size, pane.data.size_y = 0.42, 0.42
            pane.data.energy = 15 * strength
            pane.data.color = (1.0, 0.93, 0.84)
            pane.location = (side * 2.3, -1.0 + column * 0.5, top + 0.35 + row * 0.5)
            aim = Vector((0.1, 0, top)) - pane.location
            pane.rotation_euler = aim.to_track_quat("-Z", "Y").to_euler()


def sway(time: float, seed: float, size: float) -> float:
    """Slow, irregular movement, as from someone's hand."""
    return size * (noise.noise((time * 0.9, seed, 0)) + 0.35 * noise.noise((time * 2.7, seed, 5)))


def move_camera(scene: bpy.types.Scene, room: Room, top: float, frames: int) -> None:
    data = bpy.data.cameras.new("phone")
    camera = bpy.data.objects.new("phone", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    data.lens = FOCAL_MM
    data.dof.use_dof = True
    data.dof.aperture_fstop = APERTURE
    middle = Vector((0, 0, top))
    for frame in range(frames):
        t = frame / max(frames - 1, 1)
        eased = t * t * (3 - 2 * t) * 0.7 + t * 0.3
        time = frame / FPS
        place = middle + Vector(room.start).lerp(Vector(room.end), eased)
        look = middle + Vector(room.look_start).lerp(Vector(room.look_end), eased)
        if frames > 1:
            place += Vector(sway(time, seed, 0.022) for seed in (1.3, 7.7, 13.1))
            look += Vector((sway(time, 21.9, 0.018), 0, sway(time, 34.2, 0.014)))
        direction = look - place
        camera.location = place
        camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        camera.rotation_euler.rotate_axis("Z", sway(time, 55.5, 0.02) if frames > 1 else 0)
        data.dof.focus_distance = direction.length
        camera.keyframe_insert("location", frame=frame)
        camera.keyframe_insert("rotation_euler", frame=frame)
        data.dof.keyframe_insert("focus_distance", frame=frame)


def write_labels(scene: bpy.types.Scene, folder: Path) -> None:
    bpy.context.view_layer.use_pass_object_index = True
    scene.use_nodes = True
    tree = scene.node_tree
    layers = next(node for node in tree.nodes if node.type == "R_LAYERS")
    files = tree.nodes.new("CompositorNodeOutputFile")
    files.base_path = str(folder)
    files.format.file_format = "OPEN_EXR"
    files.format.color_mode = "RGB"
    files.format.color_depth = "16"
    files.format.exr_codec = "ZIP"
    files.file_slots[0].path = "label-"
    tree.links.new(layers.outputs["IndexOB"], files.inputs[0])


def render(name: str) -> None:
    room = find_room(name)
    folder = output / name
    count = max(round(room.seconds * FPS), 1)
    if (folder / f"{count - 1:04}.png").exists():
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    prepare_renderer(scene, room)
    top, known = build(room)
    light_room(scene, room, top)
    move_camera(scene, room, top, count)
    folder.mkdir(parents=True, exist_ok=True)
    write_labels(scene, folder)
    (folder / "things.json").write_text(
        json.dumps({n: {"model": t.model, "names": t.names} for n, t in known.items()}, indent=1)
    )
    scene.render.image_settings.file_format = "PNG"
    for frame in range(count):
        path = folder / f"{frame:04}.png"
        if not path.exists():
            scene.frame_set(frame)
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)


for wanted in arguments[2:]:
    for name in BENCHMARK if wanted == "benchmark" else (wanted,):
        render(name)
