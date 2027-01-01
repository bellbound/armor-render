"""Reads what is needed of a Skyrim mesh (SE and LE files) with numpy: nodes, shapes, skin and shader settings.

    nif = Nif(data); nif.nodes, nif.shapes, nif.physics, nif.attach, nif.link

Nothing is moved here: corners stay in the space of the file, `mesh.py` puts them on the body."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

SHAPES = {"BSTriShape", "BSSubIndexTriShape", "BSMeshLODTriShape", "BSDynamicTriShape", "BSLODTriShape", "NiTriShape", "NiTriStrips", "BSSegmentedTriShape"}
OLD = {"NiTriShape", "NiTriStrips", "BSLODTriShape", "BSSegmentedTriShape"}
SKINS = {"NiSkinInstance", "BSDismemberSkinInstance"}
PHYSICS = ("hdt skinned mesh physics object", "hdt havok path")
HIDDEN = 1
IDENTITY = np.eye(4)


class Reader:
    def __init__(self, data: bytes, at: int = 0):
        self.data, self.at = data, at

    def get(self, form: str):
        """One number, or a tuple of several."""
        values = struct.unpack_from("<" + form, self.data, self.at)
        self.at += struct.calcsize("<" + form)
        return values if len(values) > 1 else values[0]

    def array(self, kind: str, count: int) -> np.ndarray:
        values = np.frombuffer(self.data, kind, count, self.at)
        self.at += values.nbytes
        return values

    def skip(self, size: int):          # `r.at += r.get(...)` would forget what get moved
        self.at += int(size)

    def text(self) -> str:
        size = self.get("I")
        self.at += size
        return self.data[self.at - size:self.at].decode("cp1252", "replace").rstrip("\0")

    def transform(self) -> np.ndarray:
        """Turn, place and size as they stand in NiSkinData."""
        turn, place, scale = self.get("9f"), self.get("3f"), self.get("f")
        return matrix(place, turn, scale)


def matrix(place, turn, scale) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = np.reshape(turn, (3, 3)) * scale
    out[:3, 3] = place
    return out


@dataclass
class Node:
    name: str
    parent: int                  # block number, -1 for a root
    local: np.ndarray
    hidden: bool                 # itself or one above it


@dataclass
class Material:
    """The shader's settings in plain words."""
    kind: str = ""
    type: int = 0                # of a lighting shader: 1 environment, 2 glow, 4 face, 5 skin, 6 hair ...
    flags1: int = 0
    flags2: int = 0
    textures: list[str] = field(default_factory=lambda: [""] * 9)
    uv: tuple = (0, 0, 1, 1)     # offset, scale
    alpha: float = 1.0
    gloss: float = 30.0
    specular: tuple = (1, 1, 1)
    strength: float = 0.0        # of the specular light
    emit: tuple = (0, 0, 0)
    environment: float = 0.0
    tint: tuple = (1, 1, 1)
    falloff: tuple = (1, 1, 1, 1)
    power: float = 1.0           # of an effect
    blend: bool = False
    add: bool = False
    test: float = 0.0            # alpha below this is a hole; 0: no test


@dataclass
class Shape:
    name: str
    index: int                   # among the shapes of the file, as texture swaps count them
    parent: int
    local: np.ndarray
    hidden: bool
    verts: np.ndarray
    normals: np.ndarray | None
    uv: np.ndarray
    colors: np.ndarray | None
    tris: np.ndarray
    slots: np.ndarray | None     # per triangle the biped slot of its partition
    bones: list[str]
    binds: np.ndarray | None     # per bone: from the shape's space to the bone's
    weights: np.ndarray | None   # corners x 4
    joints: np.ndarray | None    # corners x 4, numbers in `bones`
    material: Material


class Nif:
    def __init__(self, data: bytes):
        self.data = data
        self._header()
        self.nodes: dict[int, Node] = {}
        self.shapes: list[Shape] = []
        self.failed: list[str] = []       # shapes that could not be read, with the reason
        self.attach = ""                  # the bone the whole mesh hangs on, when it names one
        self.link = ""                    # the XML of its SMP physics
        self.physics = any(s.lower().startswith(PHYSICS) for s in self.strings)
        for root in self.roots:
            self._walk(root, -1, False)

    def _header(self):
        r = Reader(self.data, self.data.index(b"\n") + 1)
        version, _, _, count, self.stream = r.get("IBIII")
        if version != 0x14020007:
            raise ValueError(f"mesh version {version:08X} is not Skyrim's")
        for _ in range(3):
            r.skip(1 + self.data[r.at])
        kinds = [r.text() for _ in range(r.get("H"))]
        which = r.array("<u2", count) & 0x7FFF
        sizes = r.array("<u4", count)
        strings, _ = r.get("II")
        self.strings = [r.text() for _ in range(strings)]
        r.skip(4 * r.get("I"))
        self.kinds = [kinds[k] for k in which]
        ends = r.at + np.cumsum(sizes, dtype="i8")
        self.starts = [r.at, *ends.tolist()]
        foot = Reader(self.data, self.starts[-1])
        self.roots = [0] if foot.at + 8 > len(self.data) else foot.array("<i4", foot.get("I")).tolist()

    def _open(self, block: int) -> Reader:
        return Reader(self.data, self.starts[block])

    def _string(self, number: int) -> str:
        return self.strings[number] if 0 <= number < len(self.strings) else ""

    def _named(self, r: Reader) -> str:
        """The start of every named block: name, extra data, controller."""
        name = self._string(r.get("i"))
        for extra in r.array("<i4", r.get("I")):
            if 0 <= extra < len(self.kinds) and self.kinds[extra] == "NiStringExtraData":
                key, value = self._open(extra).get("2i")
                if self._string(key).lower() == "prn":
                    self.attach = self._string(value)
                elif self._string(key).lower() == PHYSICS[0]:
                    self.link = self._string(value)
        r.skip(4)
        return name

    def _placed(self, r: Reader):
        name = self._named(r)
        flags = r.get("I")
        place, turn, scale = r.get("3f"), r.get("9f"), r.get("f")
        r.skip(4)
        return name, bool(flags & HIDDEN), matrix(place, turn, scale)

    def _walk(self, block: int, parent: int, hidden: bool):
        if not 0 <= block < len(self.kinds) or block in self.nodes:
            return
        kind = self.kinds[block]
        if kind in SHAPES:
            r = self._open(block)
            name, off, local = self._placed(r)
            index = len(self.shapes) + len(self.failed)
            try:
                shape = self._shape(r, kind, name, index, parent, hidden or off, local)
            except (struct.error, ValueError, IndexError) as error:
                self.failed.append(f"{name}: {error}")
                return
            if shape:
                self.shapes.append(shape)
            else:
                self.failed.append(f"{name}: empty")
            return
        if "Particle" in kind or not kind.endswith("Node"):
            return
        r = self._open(block)
        name, off, local = self._placed(r)
        self.nodes[block] = Node(name, parent, local, hidden or off)
        for child in r.array("<i4", r.get("I")).tolist():
            self._walk(child, block, hidden or off)

    def _shape(self, r, kind, name, index, parent, hidden, local) -> Shape | None:
        corners, tris, slots, skin, shader, alpha = (self._old if kind in OLD else self._new)(r, kind)
        verts = corners.get("verts")
        if verts is None or not len(verts) or not len(tris):
            return None
        if tris.max() >= len(verts):
            raise ValueError("triangles name corners that are not there")
        bones, binds = self._skin(skin, corners)
        return Shape(name, index, parent, local, hidden, verts, corners.get("normals"), corners["uv"], corners.get("colors"),
                     tris.astype("i4"), slots, bones, binds, corners.get("weights"), corners.get("joints"),
                     self._material(shader, alpha))

    def _new(self, r, kind):
        """BSTriShape and its kin. A skinned one keeps its corners with the skin's partitions."""
        r.skip(16)
        skin, shader, alpha = r.get("3i")
        layout = r.get("Q")
        tri_count, count = r.get("2H")
        size = r.get("I")
        corners, tris, slots = {}, np.zeros((0, 3), "u2"), None
        if size:
            row = int(layout & 0xF) * 4
            corners = unpack(r.array("u1", row * count).reshape(-1, row), layout)
            tris = r.array("<u2", tri_count * 3).reshape(-1, 3)
        if skin >= 0 and self.kinds[skin] in SKINS and self.stream == 100:
            found = self._partitions(skin, corners)
            if found:
                corners, tris, slots = found
        if kind == "BSDynamicTriShape":       # heads and hair: the places stand apart
            r.skip(r.get("I"))
            places = r.array("<f4", r.get("I") // 4).reshape(-1, 4)[:, :3]
            if len(places):
                corners["verts"] = places.copy()
        corners.setdefault("uv", np.zeros((len(corners.get("verts", ())), 2), "f4"))
        return corners, tris, slots, skin, shader, alpha

    def _partitions(self, skin: int, corners: dict):
        r = self._open(skin)
        _, block, _, bones = r.get("4i")
        if block < 0:
            return None
        r.skip(4 * bones)
        parts = []
        if self.kinds[skin] == "BSDismemberSkinInstance":
            parts = [r.get("2H")[1] for _ in range(r.get("I"))]
        r = self._open(block)
        count, size, row, layout = r.get("3IQ")
        if size:
            corners = unpack(r.array("u1", size).reshape(-1, row), layout)
        tris, slots = [], []
        for i in range(count):
            verts, faces, joints, strips, weights = r.get("5H")
            r.skip(2 * joints)
            if r.get("B"):
                r.skip(2 * verts)
            if r.get("B"):
                r.skip(4 * verts * weights)
            lengths = r.array("<u2", strips)
            if r.get("B"):
                r.skip(2 * int(lengths.sum()) if strips else 6 * faces)
            if r.get("B"):
                r.skip(verts * weights)
            r.skip(10)                        # level of detail, buffer, layout
            tris.append(r.array("<u2", faces * 3).reshape(-1, 3))
            slots.append(np.full(faces, parts[i] if i < len(parts) else 0, "u2"))
        if not tris:
            return None
        return corners, np.concatenate(tris), np.concatenate(slots)

    def _old(self, r, kind):
        """NiTriShape and NiTriStrips."""
        data, skin = r.get("2i")
        r.skip(8 * r.get("I") + 5)
        shader, alpha = r.get("2i")
        none = np.zeros((0, 3), "u2")
        if data < 0:
            return {}, none, None, skin, shader, alpha
        r = self._open(data)
        r.skip(4)
        count = r.get("H")
        r.skip(2)
        corners = {}
        floats = lambda n: r.array("<f4", count * n).reshape(-1, n).copy()
        if r.get("B"):
            corners["verts"] = floats(3)
        flags = r.get("H")
        r.skip(4)
        if r.get("B"):
            corners["normals"] = floats(3)
            if flags & 0x1000:
                r.skip(24 * count)
        r.skip(16)
        if r.get("B"):
            corners["colors"] = floats(4)
        corners["uv"] = floats(2) if flags & 1 else np.zeros((count, 2), "f4")
        r.skip(6)
        faces = r.get("H")
        if kind != "NiTriStrips":
            r.skip(4)
            tris = r.array("<u2", faces * 3).reshape(-1, 3) if r.get("B") else none
        else:
            lengths = [r.get("H") for _ in range(r.get("H"))]
            tris = [unstrip(r.array("<u2", n)) for n in lengths] if r.get("B") else []
            tris = np.concatenate(tris) if tris else none
        return corners, tris, None, skin, shader, alpha

    def _skin(self, block: int, corners: dict):
        """Names of the bones and the way from the shape into each. Old files keep the weights here too."""
        if block < 0 or self.kinds[block] not in SKINS:
            return [], None
        r = self._open(block)
        data, _, _, count = r.get("4i")
        bones = [self._string(self._open(b).get("i")) if 0 <= b < len(self.kinds) else "" for b in r.array("<i4", count)]
        if data < 0 or not count:
            return [], None
        r = self._open(data)
        r.transform()
        count, has_weights = r.get("IB")
        binds, rows = [], []
        for bone in range(count):
            binds.append(r.transform())
            r.skip(16)
            corner_count = r.get("H")
            if has_weights:
                rows.append((bone, r.array(np.dtype([("corner", "<u2"), ("weight", "<f4")]), corner_count)))
        if "weights" not in corners and rows:
            corners["weights"], corners["joints"] = strongest(rows, len(corners["verts"]))
        if "weights" not in corners:
            return [], None
        return bones, np.array(binds)

    def _material(self, shader: int, alpha: int) -> Material:
        m = Material()
        if alpha >= 0 and self.kinds[alpha] == "NiAlphaProperty":
            r = self._open(alpha)
            self._skip_name(r)
            flags, limit = r.get("HB")
            m.blend = bool(flags & 1)
            m.add = m.blend and flags >> 5 & 15 == 0
            m.test = max(limit, 1) / 255 if flags >> 9 & 1 else 0.0
        if shader < 0:
            return m
        m.kind = self.kinds[shader]
        r = self._open(shader)
        if m.kind == "BSLightingShaderProperty":
            m.type = r.get("I")
            self._skip_name(r)
            m.flags1, m.flags2 = r.get("2I")
            m.uv = r.get("4f")
            textures = r.get("i")
            *color, much = r.get("4f")
            m.emit = tuple(c * much for c in color)
            r.skip(4)
            m.alpha, _, m.gloss = r.get("3f")
            m.specular = r.get("3f")
            m.strength, _, _ = r.get("3f")
            if m.type == 1:
                m.environment = r.get("f")
            elif m.type in (5, 6):
                m.tint = r.get("3f")
            if textures >= 0:
                r = self._open(textures)
                for i in range(min(r.get("I"), 9)):
                    m.textures[i] = r.text()
        elif m.kind == "BSEffectShaderProperty":
            self._skip_name(r)
            m.flags1, m.flags2 = r.get("2I")
            m.uv = r.get("4f")
            m.textures[0] = r.text()
            r.skip(4)
            m.falloff = r.get("4f")
            *m.emit, m.alpha = r.get("4f")
            m.power, _ = r.get("2f")
            m.textures[3] = r.text()
        return m

    @staticmethod
    def _skip_name(r: Reader):
        r.skip(4)
        r.skip(4 * r.get("I") + 4)


def unpack(rows: np.ndarray, layout: int) -> dict:
    """The packed corners of an SE shape."""
    has = int(layout) >> 44
    start = lambda k: int(layout) >> 4 * k & 0xF
    part = lambda k, offset, size: np.ascontiguousarray(rows[:, start(k) * 4 + offset:start(k) * 4 + offset + size])
    out = {}
    if has & 1:
        out["verts"] = np.ascontiguousarray(rows[:, :12]).view("<f4").reshape(-1, 3).copy()
    if has & 2:
        out["uv"] = part(2, 0, 4).view("<f2").reshape(-1, 2).astype("f4")
    if has & 8:
        out["normals"] = part(4, 0, 3).astype("f4") / 127.5 - 1
    if has & 32:
        out["colors"] = part(6, 0, 4).astype("f4") / 255
    if has & 64:
        out["weights"] = part(7, 0, 8).view("<f2").reshape(-1, 4).astype("f4")
        out["joints"] = part(7, 8, 4)
    return out


def unstrip(strip: np.ndarray) -> np.ndarray:
    if len(strip) < 3:
        return np.zeros((0, 3), "u2")
    tris = np.stack([strip[:-2], strip[1:-1], strip[2:]], 1)
    tris[1::2] = tris[1::2, ::-1]
    a, b, c = tris.T
    return tris[(a != b) & (b != c) & (a != c)]


def strongest(rows, count: int):
    """The four strongest bones of each corner, from the lists the bones keep."""
    corner = np.concatenate([r["corner"] for _, r in rows]).astype("i8")
    weight = np.concatenate([r["weight"] for _, r in rows])
    bone = np.concatenate([np.full(len(r), b) for b, r in rows])
    order = np.lexsort((-weight, corner))
    corner, weight, bone = corner[order], weight[order], bone[order]
    rank = np.arange(len(corner)) - np.searchsorted(corner, corner)
    keep = (rank < 4) & (corner < count)
    weights, joints = np.zeros((count, 4), "f4"), np.zeros((count, 4), "i4")
    weights[corner[keep], rank[keep]] = weight[keep]
    joints[corner[keep], rank[keep]] = bone[keep]
    return weights, joints
