"""Puts the meshes of a look on a body: `Fitting(files).dress(look)` -> Dressed, everything in the space of the body.

The bones stand as in the load order's skeleton; what a mesh stores in the space of a bone lands where that bone is."""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from threading import Lock, RLock

import numpy as np

from . import physics
from .model import REGIONS, Look, Part
from .nif import Material, Nif, Shape
from .pose import bones
from .zones import Body

CHARACTER = "meshes/actors/character/"
SKELETONS = (CHARACTER + "character assets/skeleton.nif", CHARACTER + "character assets female/skeleton_female.nif")
ASSETS = CHARACTER + "character assets/"
BODIES = (                                    # (file, slot) per sex; the last ones close the holes of the head
    ((ASSETS + "malebody_1.nif", 32), (ASSETS + "malehands_1.nif", 33), (ASSETS + "malefeet_1.nif", 37),
     (ASSETS + "malehead.nif", 30), (ASSETS + "eyesmale.nif", 30)),
    ((ASSETS + "femalebody_1.nif", 32), (ASSETS + "femalehands_1.nif", 33), (ASSETS + "femalefeet_1.nif", 37),
     (ASSETS + "femalehead.nif", 30), (ASSETS + "eyesfemale.nif", 30)),
)
SHIELD = 39
UPRIGHT = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])      # a shield lies on its face in its file
NEVER = 255                                   # a triangle no slot hides: the neck of a head
CHILD = re.compile(r"child|toddler|/kids?\b|/young/")
SKIN = re.compile(r"actors/character/(?!.*(hair|eyes|tail|mouth)).*(body|hands|feet|head|skin|etc)[^/]*\.dds$"
                  r"|/(fe)?male(body|hands|feet|head)[^/]*\.dds$")
HELPER = re.compile(r"virtual ?(body|ground|hands?|feet|head|leg|thigh)|collision|collider|\bproxy\b|editormarker"
                    r"|^(ground|col)[ _]?\d*$")
FACE, SKIN_TINT, HAIR_TINT = 4, 5, 6                        # shader types
REFRACTION = 1 << 15
GROWN = (31, 40, 41, 42, 43, 44, 47)          # tails, ears, horns: textured like skin they are still the piece
TORSO = [REGIONS.index(region) for region in ("chest", "belly", "pelvis")]
TEXTURE_SET = (0, 1, 5, 2, 3, 4, 6, 7)        # where a mesh keeps the eight paths of a texture set record
SPREAD, CELL = 2.2, 2.0                       # the display dummy: details of the torso narrower than twice this go; how finely it is sampled
CREASE = 0.6                                  # how far a crease of the hip is filled
HOLE = 9                                      # an opening of a body narrower than this is anatomy, not the edge to the next part


BONES = [(re.compile(pattern), region) for pattern, region in (
    (r"finger|thumb|hand|magicnode|weapon|shield", "hand"), (r"forearm|elbow", "forearm"),
    (r"upperarm|uparm|bicep", "upper_arm"), (r"clavicle|shoulder|pauldron", "chest"), (r"toe|foot|ankle", "foot"),
    (r"calf|knee|shin", "calf"), (r"thigh|leg", "thigh"),
    (r"butt|pelvis|genital|vagina|pussy|clit|anus|labia|scrotum|penis|\bsos|hip|\bcom\b|tail", "pelvis"),
    (r"breast|nipple|spine2|chest|ribs?\b", "chest"), (r"belly|spine|waist", "belly"), (r"neck", "neck"),
    (r"head|jaw|eye|ear|hair|lip|brow", "head"))]


class NothingToDraw(ValueError):
    """The look has no picture; the message is the reason to keep."""


@dataclass
class Piece:
    """One shape where it is on the body."""
    name: str
    verts: np.ndarray
    normals: np.ndarray
    uv: np.ndarray
    colors: np.ndarray | None
    tris: np.ndarray
    material: Material
    turn: np.ndarray             # how the shape was turned, for normal maps in its own space
    skin: bool                   # bare body, of the mannequin or in the armor's own mesh
    body: bool                   # belongs to the mannequin
    regions: np.ndarray | None   # per corner, only for skin
    raw: Shape = None
    stand: bool = False          # drawn as the grey mannequin
    dummy: tuple | None = None   # (corners, normals) of the mannequin as it is drawn, the torso without details
    leads: list[str] = field(default_factory=list)      # per bone of the shape the one of the skeleton it follows; without a skin one for all
    rig: physics.Rig | None = None                      # what of it hangs loose; the same for all shapes of a mesh
    loose: np.ndarray | None = None                     # per corner, only while cover.py counts: swinging cloth


@dataclass
class Dressed:
    look: Look
    pieces: list[Piece]          # the look's own
    body: list[Piece]            # what of the mannequin still shows
    physics: bool
    alone: bool = False          # a shield: no body with it
    lost: list[str] = field(default_factory=list)       # why meshes of the look are missing
    places: dict[str, float] = field(default_factory=dict)
    settled: list[Piece] | None = None       # the pieces in their pose, when that was worked out ahead


def norm(path: str) -> str:
    return path.replace("\\", "/").lower().strip().strip("/")


def texture_path(path: str) -> str:
    """As the game finds it, however the mesh writes it."""
    path = re.sub(r"/+", "/", norm(path))
    if not path:
        return ""
    return "textures/" + (path.split("textures/", 1)[1] if "textures/" in path else path.removeprefix("data/"))


def region_of(bone: str) -> int:
    """Number of the region a bone moves, or -1."""
    name = re.sub(r"\[.*?\]", "", bone.lower())
    for pattern, region in BONES:
        if pattern.search(name):
            return REGIONS.index(region)
    return -1


class Skeleton:
    def __init__(self, data: bytes):
        self.nodes = Nif(data).nodes
        self.places = nodes_placed(None, nodes=self.nodes)[0]

    def motion(self, turned: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Per bone the way from where it stands to where a pose has it; `turned`: bones as seen from the one above them."""
        done, out = {}, {}
        for block, node in self.nodes.items():
            name = node.name.lower()
            done[block] = done[node.parent] @ turned.get(name, node.local) if node.parent in done else np.eye(4)
            out.setdefault(name, done[block] @ np.linalg.inv(self.places[name]))
        return out

    def way(self, turned: dict[str, np.ndarray], stages: int):
        """`motion` for each stage on the way into a pose, the last one is the pose."""
        locals_ = {n.name.lower(): n.local for n in self.nodes.values()}
        names = [name for name in turned if name in locals_]
        if names:
            start, end = np.array([locals_[n] for n in names]), np.array([turned[n] for n in names])
            for i in range(1, stages):
                yield self.motion(dict(zip(names, physics.between(start, end, i / stages))))
        yield self.motion(turned)

    def get(self, bone: str):
        return self.places.get(bone.lower())


def nodes_placed(nif: Nif | None, skeleton: Skeleton | None = None,
                 nodes: dict | None = None) -> tuple[dict[str, np.ndarray], dict[int, np.ndarray]]:
    """Where each node of a file is, by name and by block; those the skeleton knows are where it has them."""
    done, out = {}, {}
    for block, node in (nif.nodes if nodes is None else nodes).items():          # parents come first
        known = skeleton.get(node.name) if skeleton and node.name else None
        above = done.get(node.parent)
        done[block] = known if known is not None else node.local if above is None else above @ node.local
        if above is None and known is None:        # a root's own place does not count in the game
            done[block] = np.eye(4)
        out.setdefault(node.name.lower(), done[block])
    return out, done


def hung(nif: Nif) -> dict[int, np.ndarray]:
    """Where the nodes of a mesh are that hangs on one bone as a whole, seen from that bone. A node with the bone's name is the bone."""
    done = {}
    for block, node in nif.nodes.items():
        own = np.eye(4) if node.parent not in done or node.name.lower() == nif.attach.lower() else node.local
        done[block] = done.get(node.parent, np.eye(4)) @ own
    return done


def unit(a: np.ndarray) -> np.ndarray:
    return (a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)).astype("f4")


def normals_of(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Smooth over the seams of the texture, where corners stand twice."""
    place = np.rint(verts * 100).astype("i8") + (1 << 20)
    _, same = np.unique(place[:, 0] << 42 | place[:, 1] << 21 | place[:, 2], return_inverse=True)
    a, b, c = (verts[tris[:, i]] for i in range(3))
    face, out, count = np.cross(b - a, c - a), np.zeros((len(verts), 3)), int(same.max()) + 1
    for axis in range(3):
        out[:, axis] = sum(np.bincount(same[tris[:, i]], face[:, axis], count) for i in range(3))[same]
    return unit(out)


def rims(points: np.ndarray, lines: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The open edges of a body: (the points on them, the number of each one's loop, the width of its loop)."""
    corners, ends = np.unique(lines, return_inverse=True)
    ends, label = ends.reshape(-1, 2), np.arange(len(corners))
    while len(corners):                           # each loop takes its lowest number
        before = label.copy()
        np.minimum.at(label, ends.ravel(), np.repeat(label[ends].min(1), 2))
        label = label[label]
        if (label == before).all():
            break
    low, high = np.full((len(corners), 3), np.inf), np.full((len(corners), 3), -np.inf)
    np.minimum.at(low, label, points[corners])
    np.maximum.at(high, label, points[corners])
    return corners, label, (high - low).max(1, initial=0)[label]


def dummy(parts: list) -> list:
    """Bodies as a display dummy: (corners, normals) for each (corners, normals, triangles, regions) of one mesh.

    Every point of the torso moves onto the mean surface around it, so no anatomy is left but the figure stays.
    For pictures only, never for measuring."""
    if not any(np.isin(regions, TORSO).any() for *_, regions in parts):
        return [(verts, normals) for verts, normals, _, _ in parts]
    starts = np.cumsum([0] + [len(p[0]) for p in parts])
    verts, regions = np.concatenate([p[0] for p in parts]), np.concatenate([p[3] for p in parts])
    tris = np.concatenate([p[2] + at for p, at in zip(parts, starts)])
    torso, main = np.isin(regions, [-1, *TORSO]), max(range(len(parts)), key=lambda i: len(parts[i][0]))

    # the surface of the body itself in samples: middle, direction (as long as the area is big), share of torso
    trunk = torso | np.isin(regions, [REGIONS.index(name) for name in ("neck", "upper_arm", "thigh")])
    faces = tris[(tris >= starts[main]).all(1) & (tris < starts[main + 1]).all(1) & trunk[tris].any(1)]
    corners = verts[faces]
    middle, facing = corners.mean(1), np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    outside = np.concatenate([p[1] for p in parts])[faces].sum(1)
    facing *= np.where((facing * outside).sum(1) < 0, -1, 1)[:, None]          # whichever way round the triangles are
    area = np.maximum(np.linalg.norm(facing, axis=1), 1e-9)
    side = np.argmax(np.concatenate([facing, -facing], 1), 1)                  # front and back of something thin stay apart
    cell = np.concatenate([np.floor(middle / CELL).astype("i8"), side[:, None]], 1)
    _, cell = np.unique(cell, axis=0, return_inverse=True)
    cell = cell.ravel()
    add = lambda values: np.stack([np.bincount(cell, v) for v in values.T], 1)
    size = np.bincount(cell, area)
    middle, facing = (add(middle * area[:, None]) / size[:, None]).astype("f4"), add(facing).astype("f4")
    belongs = (np.bincount(cell, area * torso[faces].mean(1)) / size).astype("f4")

    near, straight = np.flatnonzero(trunk), unit(facing)
    move, beyond = np.zeros_like(verts), np.where(regions == REGIONS.index("pelvis"), CREASE, 0)
    beyond[: starts[main]] = beyond[starts[main + 1]:] = np.inf               # anatomy that is a shape of its own: onto the surface
    for i in range(0, len(near), 2048):
        some = near[i:i + 2048]
        far = ((verts[some] ** 2).sum(1)[:, None] + (middle ** 2).sum(1) - 2 * verts[some] @ middle.T) / (2 * SPREAD ** 2)
        weight = np.exp(far.min(1, keepdims=True) - far)
        out = unit(weight @ facing)
        weight = weight * np.maximum(out @ facing.T, 0) + 1e-12
        weight /= weight.sum(1, keepdims=True)
        out = unit(weight @ straight)
        step = ((weight @ middle - verts[some]) * out).sum(1)
        move[some] = (np.minimum(step, beyond[some]) * np.clip(2 * weight @ belongs - 0.2, 0, 1))[:, None] * out

    place = np.rint(verts * 100).astype("i8") + (1 << 20)
    _, first, same = np.unique(place[:, 0] << 42 | place[:, 1] << 21 | place[:, 2], return_index=True, return_inverse=True)
    edges = np.concatenate([same[tris][:, pair] for pair in ([0, 1], [1, 2], [2, 0])])
    lines, times = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], 1), axis=0, return_counts=True)
    points, move = verts[first], move[first]
    rim, loop, width = rims(points, lines[times == 1])
    for ring in np.unique(loop):
        ends = rim[loop == ring]
        if width[loop == ring][0] < HOLE and (regions[first][ends] == REGIONS.index("pelvis")).any():
            move[ends] = (points[ends] + move[ends]).mean(0) - points[ends]       # an opening for anatomy: drawn shut
        else:                                     # there it meets the next part: stands still
            gap = np.full(len(points), np.inf)
            for end in points[ends]:
                gap = np.minimum(gap, ((points - end) ** 2).sum(1))
            move *= np.clip(np.sqrt(gap) / 6, 0, 1)[:, None]
    out = (verts + move[same]).astype("f4")
    normals = normals_of(out, tris)
    return [(out[i:j], normals[i:j]) for i, j in zip(starts, starts[1:])]


def bone_matrices(shape: Shape, nif: Nif, nodes: dict, skeleton: Skeleton) -> np.ndarray:
    """Per bone the way from the shape's space to the body's.

    A bone the skeleton does not have (cloth physics) goes along with the strongest one it does have, as when the mesh was bound."""
    weight = np.bincount(shape.joints.ravel(), sound(shape.weights).ravel(), len(shape.bones))
    known = [skeleton.get(b) is not None for b in shape.bones]
    out = np.tile(np.eye(4), (len(shape.bones), 1, 1))
    for i, bone in enumerate(shape.bones):
        if known[i]:
            out[i] = skeleton.get(bone) @ shape.binds[i]
        elif bone.lower() in nodes:
            out[i] = nodes[bone.lower()] @ shape.binds[i]
    if any(known) and not all(known):
        lead = max((i for i in range(len(known)) if known[i]), key=lambda i: weight[i])
        out[[i for i in range(len(known)) if not known[i]]] = out[lead]
    return out


def sound(weights: np.ndarray) -> np.ndarray:
    """Weights that add up to 1. Some meshes hold corners with no weight, or one that is no number: those follow their first bone."""
    weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    total = weights.sum(1, keepdims=True)
    lost = total[:, 0] < 1e-6
    weights = weights / np.where(lost[:, None], 1, total)
    weights[lost] = [1, 0, 0, 0]
    return weights


def place(shape: Shape, nif: Nif, nodes: dict, placed: dict, skeleton: Skeleton, hang: np.ndarray | None = None):
    """(corners, normals, the turn of the whole) on the body; `nodes` and `placed` as `nodes_placed` gives them.

    `hang`: where a mesh without a skin goes instead."""
    normals = shape.normals if shape.normals is not None else normals_of(shape.verts, shape.tris)
    if shape.binds is not None and shape.joints.max() < len(shape.bones) == len(shape.binds):
        bones = bone_matrices(shape, nif, nodes, skeleton)
        weights = sound(shape.weights)
        blend = np.einsum("ij,ijkl->ikl", weights, bones[shape.joints][:, :, :3], optimize=True)
        verts = np.einsum("ikl,il->ik", blend[:, :, :3], shape.verts) + blend[:, :, 3]
        normals = np.einsum("ikl,il->ik", blend[:, :, :3], normals)
        turn = blend[:, :, :3].mean(0)
    else:
        hang = skeleton.get(nif.attach) if hang is None else hang
        if hang is not None:
            placed = hung(nif)
        whole = placed.get(shape.parent, np.eye(4)) @ shape.local
        whole = whole if hang is None else hang @ whole
        turn = whole[:3, :3]
        verts, normals = shape.verts @ turn.T + whole[:3, 3], normals @ turn.T
    return verts.astype("f4"), unit(normals), turn / max(np.cbrt(abs(np.linalg.det(turn))), 1e-6)


def follower(nif: Nif, skeleton: Skeleton):
    """name -> the bone of the body it is or hangs on, or ""."""
    above = {n.name.lower(): nif.nodes[n.parent].name.lower() for n in nif.nodes.values() if n.parent in nif.nodes}
    body = lambda name: region_of(name) >= 0 and skeleton.get(name) is not None

    def known(name: str) -> str:
        seen = set()
        while name and not body(name) and name not in seen:
            seen.add(name)
            name = above.get(name, "")
        return name if body(name) else ""

    return known


def leads(shape: Shape, nif: Nif, nodes: dict, skeleton: Skeleton) -> list[str]:
    """For `Piece.leads`. A bone the skeleton does not have (cloth physics) follows the one it hangs on, else the nearest of the body."""
    known = follower(nif, skeleton)
    if shape.binds is None:
        parent = nif.nodes.get(shape.parent)
        hang = nif.attach.lower()
        return [hang if skeleton.get(hang) is not None else known(parent.name.lower()) if parent else ""]
    out = [bone.lower() if skeleton.get(bone) is not None else known(bone.lower()) for bone in shape.bones]
    places = {name: at[:3, 3] for name, at in skeleton.places.items() if name.startswith("npc ") and region_of(name) >= 0}
    for i, bone in enumerate(shape.bones):
        if not out[i] and places:
            at = nodes[bone.lower()][:3, 3] if bone.lower() in nodes else np.linalg.inv(shape.binds[i])[:3, 3]
            out[i] = min(places, key=lambda name: ((places[name] - at) ** 2).sum())
    return out


def in_pose(piece: Piece, motion: dict[str, np.ndarray]) -> Piece:
    """The piece bent along with the bones, from where it is on the standing body."""
    bones = np.array([motion.get(name, np.eye(4)) for name in piece.leads or [""]])
    if piece.raw.binds is not None and piece.raw.joints.max() < len(bones):
        blend = np.einsum("ij,ijkl->ikl", sound(piece.raw.weights), bones[piece.raw.joints][:, :, :3], optimize=True)
    else:
        blend = np.broadcast_to(bones[0][:3], (len(piece.verts), 3, 4))
    move = lambda verts, normals: ((np.einsum("ikl,il->ik", blend[:, :, :3], verts) + blend[:, :, 3]).astype("f4"),
                                   unit(np.einsum("ikl,il->ik", blend[:, :, :3], normals)))
    verts, normals = move(piece.verts, piece.normals)
    turn = blend[:, :, :3].mean(0)
    size = np.cbrt(abs(np.linalg.det(turn)))
    return replace(piece, verts=verts, normals=normals, dummy=piece.dummy and move(*piece.dummy), turn=turn @ piece.turn / max(size, 1e-6))


def thinned(piece: Piece, corners: int = 2500) -> Piece:
    """With fewer corners, to feel where the body is; not to be drawn."""
    few, raw = slice(None, None, max(1, len(piece.verts) // corners)), piece.raw
    if raw.joints is not None:
        raw = replace(raw, joints=raw.joints[few], weights=raw.weights[few])
    return replace(piece, verts=piece.verts[few], normals=piece.normals[few], dummy=None, raw=raw)


def corner_regions(shape: Shape, nif: Nif) -> np.ndarray:
    """The region of each corner by its dominant bone; an unknown bone counts as the one it hangs on."""
    if not shape.bones or shape.joints is None:
        return np.full(len(shape.verts), -1, "i4")
    above = {n.name: nif.nodes[n.parent].name for n in nif.nodes.values() if n.parent in nif.nodes}
    table = []
    for bone in shape.bones:
        while (region := region_of(bone)) < 0 and bone in above:
            bone = above[bone]
        table.append(region)
    lead = shape.joints[np.arange(len(shape.joints)), sound(shape.weights).argmax(1)]
    return np.array(table, "i4")[np.minimum(lead, len(table) - 1)]


def swapped(shape: Shape, shapes: list[Shape], swaps) -> Material:
    """The shape's material with the texture set that is meant for it."""
    names = {s.name.lower() for s in shapes}
    for swap in swaps:
        named = swap.shape.lower() in names
        if swap.shape.lower() == shape.name.lower() if named else swap.index == shape.index:
            textures = [""] * 9
            for path, slot in zip(swap.textures, TEXTURE_SET):
                textures[slot] = path or ""
            textures[0] = textures[0] or shape.material.textures[0]
            return replace(shape.material, textures=textures)
    return shape.material


def is_skin(material: Material) -> bool:
    if material.kind != "BSLightingShaderProperty":
        return False
    return material.type in (FACE, SKIN_TINT) or bool(SKIN.search(texture_path(material.textures[0])))


def is_helper(shape: Shape, material: Material) -> bool:
    """Shapes the game does not show: hidden, for the physics only, or heat haze."""
    m = material
    return (shape.hidden or m.kind not in ("BSLightingShaderProperty", "BSEffectShaderProperty") or not m.textures[0].strip()
            or bool(m.flags1 & REFRACTION) or m.alpha < 0.02 or bool(HELPER.search(shape.name.lower())))


def faded_in(nif: Nif, part: Part) -> list:
    """Bound shields: clear in the file, the game's magic fades them in."""
    clear = [(s, m) for s in nif.shapes if (m := swapped(s, nif.shapes, part.swaps)).kind == "BSLightingShaderProperty" and m.alpha < 0.02]
    return [(s, m) for s, m in ((s, replace(m, alpha=1.0)) for s, m in clear) if not is_helper(s, m)]


def as_dummies(pieces: list[Piece]) -> list:
    shown = dummy([(p.verts, p.normals, p.tris, p.regions) for p in pieces])
    for p, one in zip(pieces, shown):
        p.dummy = one
    return shown


class Fitting:
    def __init__(self, files, keep: int = 16):
        self.files, self.keep = files, keep
        self.skeletons, self.bodies, self.zones = {}, {}, {}
        self.meshes: dict[str, Nif] = {}          # oldest first; several threads use both
        self.dummies: dict[tuple, list] = {}
        self.lock, self.building = Lock(), RLock()       # building: the mannequin, once for all threads

    def nif(self, path: str) -> Nif:
        path = norm(path)
        path = path if path.startswith("meshes/") else "meshes/" + path
        with self.lock:
            found = self.meshes.pop(path, None)
        if found is None:
            data = self.files.read(path)
            if data is None:
                raise NothingToDraw(f"mesh not found: {path}")
            try:
                found = Nif(data)
            except Exception as error:
                raise NothingToDraw(f"mesh not readable: {path}: {error}") from error
        with self.lock:
            self.meshes[path] = found
            while len(self.meshes) > self.keep:
                del self.meshes[next(iter(self.meshes))]
        return found

    def skeleton(self, sex: int) -> Skeleton:
        if sex not in self.skeletons:
            data = self.files.read(SKELETONS[sex]) or self.files.read(SKELETONS[0])
            if data is None:
                raise FileNotFoundError(f"no skeleton: {SKELETONS[sex]}")
            self.skeletons[sex] = Skeleton(data)
        return self.skeletons[sex]

    def mannequin(self, sex: int) -> list[Piece]:
        """The whole body; each triangle keeps the slot that hides it."""
        with self.building:
            return self._mannequin(sex)

    def _mannequin(self, sex: int) -> list[Piece]:
        if sex not in self.bodies:
            out = []
            for path, slot in BODIES[sex]:
                try:
                    nif = self.nif(path)
                except NothingToDraw:
                    continue                      # a load order without this part
                (nodes, placed), start = nodes_placed(nif, self.skeleton(sex)), len(out)
                for shape in nif.shapes:
                    if shape.hidden:
                        continue
                    slots = np.zeros(len(shape.tris), "i4") if shape.slots is None else shape.slots.astype("i4")
                    shape.slots = np.select([slots >= 200, slots >= 100, slots >= 30], [NEVER, slots - 100, slots], slot)
                    verts, normals, turn = place(shape, nif, nodes, placed, self.skeleton(sex))
                    regions = corner_regions(shape, nif)
                    if slot == 30:                # no bone of its own moves the neck, but it is a partition of the head
                        regions[:] = REGIONS.index("head")
                        regions[shape.tris[shape.slots == NEVER]] = REGIONS.index("neck")
                    out.append(Piece(shape.name, verts, normals, shape.uv, None, shape.tris, shape.material, turn, True, True, regions, shape, True,
                                     leads=leads(shape, nif, nodes, self.skeleton(sex))))
                as_dummies(out[start:])
            self.bodies[sex] = out
        return self.bodies[sex]

    def dress(self, look: Look) -> Dressed:
        skeleton, pieces, claimed, moves, reasons = self.skeleton(look.sex), [], look.claimed, False, []
        alone = bool(look.slots & bit(SHIELD))
        for part in look.parts:
            if CHILD.search(norm(part.mesh)):
                raise NothingToDraw("a child's mesh")
        for part in look.parts:
            try:
                nif = self.nif(part.mesh)
            except NothingToDraw as error:
                reasons.append(str(error))
                continue
            moves |= nif.physics
            alone &= nif.attach.lower() in ("", "shield") and all(s.binds is None for s in nif.shapes)
            pieces += self.pieces(part, nif, skeleton, UPRIGHT if alone else None)
        if not pieces:
            raise NothingToDraw("; ".join(reasons) or "no visible shapes: " + ", ".join(p.mesh for p in look.parts))
        if look.tint:                             # hair is dyed by the game: its material has only the colour it was made with
            pieces = [replace(p, material=replace(p.material, tint=look.tint)) if p.material.type == HAIR_TINT else p for p in pieces]
        if claimed & bit(32):                     # the body's mesh goes as a whole where the armor brings its own arms and legs
            for p in pieces:
                if p.raw.slots is not None:
                    claimed |= sum(bit(s) for s in (34, 38) if (p.raw.slots == s).any())
        body = [] if alone else [q for p in self.mannequin(look.sex) if (q := without(p, claimed))]
        return Dressed(look, pieces, body, moves, alone, reasons, {} if alone else self.zoned(look.sex).places(pieces))

    def pose(self, dressed: Dressed) -> Dressed:
        """In the pose its look asks for, with what has physics hanging loose. A shield alone has neither."""
        pose, loose = dressed.look.pose, any(p.rig for p in dressed.pieces)
        if dressed.alone or pose is None and not loose:
            return dressed
        skeleton = self.skeleton(dressed.look.sex)
        turned = bones(pose, self.files) if pose else {}
        motion = skeleton.motion(turned) if pose else {}
        if loose:
            pieces = dressed.settled or self.settled(dressed, skeleton, turned, motion)
        else:
            pieces = [in_pose(p, motion) for p in dressed.pieces]
        return replace(dressed, pieces=pieces, body=[in_pose(p, motion) for p in dressed.body] if pose else dressed.body)

    def settled(self, dressed: Dressed, skeleton: Skeleton, turned: dict, motion: dict, swing=None) -> list[Piece]:
        """The pieces after their physics came to rest; `swing`: of `physics.settle`."""
        surface = [thinned(p) for p in self.mannequin(dressed.look.sex) + [p for p in dressed.pieces if p.stand and not p.rig]]
        as_skin = lambda parts: physics.Skin(np.concatenate([p.verts for p in parts]), np.concatenate([p.normals for p in parts]))
        stages = [({}, as_skin(surface))]
        if turned:
            stages += [(m, as_skin([in_pose(p, m) for p in surface])) for m in skeleton.way(turned, physics.STAGES)]
        ways = {}
        for one in {id(p.rig): p.rig for p in dressed.pieces if p.rig}.values():
            mine = [p for p in dressed.pieces if p.rig is one and p.raw.binds is not None and p.raw.joints.max() < len(p.raw.bones)]
            touching = [([b.lower() for b in p.raw.bones], p.raw.joints[np.arange(len(p.verts)), sound(p.raw.weights).argmax(1)], p.verts) for p in mine]
            ways[id(one)] = physics.settle(one, stages, touching, swing)
        out = []
        for p in dressed.pieces:
            if p.rig and (way := ways[id(p.rig)]) and p.raw.binds is not None:
                own = [f"{b.lower()}\0loose" if b.lower() in way else lead for b, lead in zip(p.raw.bones, p.leads)]
                out.append(in_pose(replace(p, leads=own), motion | {f"{name}\0loose": m for name, m in way.items()}))
            else:
                out.append(in_pose(p, motion) if turned else p)
        return out

    def zoned(self, sex: int) -> Body:
        with self.building:
            if sex not in self.zones:
                self.zones[sex] = Body(self.mannequin(sex))
            return self.zones[sex]

    def pieces(self, part: Part, nif: Nif, skeleton: Skeleton, hang=None) -> list[Piece]:
        (nodes, placed), out = nodes_placed(nif, skeleton), []
        rig = physics.rig(nif, self.files, skeleton, nodes, follower(nif, skeleton)) if hang is None else None
        shown = [(s, m) for s in nif.shapes if not is_helper(s, m := swapped(s, nif.shapes, part.swaps))]
        for shape, material in shown or faded_in(nif, part):
            verts, normals, turn = place(shape, nif, nodes, placed, skeleton, hang)
            if not np.isfinite(verts).all():
                continue
            skin = is_skin(material)
            regions = corner_regions(shape, nif) if skin else None
            stand = skin and bool(part.slots & ~sum(map(bit, GROWN)))
            out.append(Piece(shape.name, verts, normals, shape.uv, shape.colors, shape.tris, material, turn, skin, False, regions, shape, stand,
                             leads=leads(shape, nif, nodes, skeleton), rig=rig))
        if stands := [p for p in out if p.stand]:         # recolours share their mesh: smoothed once
            key = (part.mesh, id(skeleton), tuple(p.raw.index for p in stands))
            if found := self.dummies.get(key):
                for p, one in zip(stands, found):
                    p.dummy = one
            else:
                found = as_dummies(stands)
                with self.lock:
                    self.dummies[key] = found
                    while len(self.dummies) > self.keep:
                        del self.dummies[next(iter(self.dummies))]
        return out


def bit(slot: int) -> int:
    return 1 << slot - 30


def own_slots(nif: Nif) -> int:
    """The biped slots a mesh names itself, for one without a record."""
    found = {int(s) % 100 for shape in nif.shapes if shape.slots is not None for s in np.unique(shape.slots)}      # 130, 230: of a head
    return sum(bit(s) for s in found if 30 <= s < 62)


def without(piece: Piece, claimed: int) -> Piece | None:
    """The part of the mannequin that no claimed slot hides."""
    hidden = [s for s in range(30, 62) if claimed & bit(s)]
    keep = ~np.isin(piece.raw.slots, hidden)
    return piece if keep.all() else replace(piece, tris=piece.tris[keep]) if keep.any() else None
