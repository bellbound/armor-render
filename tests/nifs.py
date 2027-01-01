"""Small meshes and textures made on the spot: the bytes of a .nif and a .dds, and a load order that holds them."""
import struct

import numpy as np

EYE = (1, 0, 0, 0, 1, 0, 0, 0, 1)
SE, LE = 100, 83
ENVIRONMENT, OWN_EMIT, TWO_SIDED = 1 << 7, 1 << 22, 1 << 4


class Nif:
    """Blocks are added one by one; each call gives the block's number."""

    def __init__(self, stream=SE):
        self.stream, self.blocks, self.strings = stream, [], []

    def add(self, kind, data=b""):
        self.blocks.append((kind, data))
        return len(self.blocks) - 1

    def text(self, value):
        if value not in self.strings:
            self.strings.append(value)
        return self.strings.index(value)

    def named(self, name, extra=()):
        return struct.pack(f"<iI{len(extra)}ii", self.text(name), len(extra), *extra, -1)

    def placed(self, name, at=(0, 0, 0), extra=(), hidden=False, turn=EYE):
        return self.named(name, extra) + struct.pack("<I3f9ffi", int(hidden), *at, *turn, 1.0, -1)

    def node(self, name, children=(), at=(0, 0, 0), extra=()):
        return self.add("NiNode", self.placed(name, at, extra) + struct.pack(f"<I{len(children)}iI", len(children), *children, 0))

    def attach(self, bone):
        return self.add("NiStringExtraData", struct.pack("<2i", self.text("Prn"), self.text(bone)))

    def material(self, diffuse="", *, flags1=0, flags2=TWO_SIDED, alpha=1.0, emit=(0, 0, 0), kind=0):
        paths = [diffuse, *[""] * 8]
        textures = self.add("BSShaderTextureSet", struct.pack("<I", 9) + b"".join(struct.pack("<I", len(p)) + p.encode() for p in paths))
        data = struct.pack("<I", kind) + self.named("") + struct.pack("<2I4fi4fI3f3f3f", flags1, flags2, 0, 0, 1, 1, textures, *emit, 1.0, 3,
                                                                          alpha, 0, 30, 1, 1, 1, 0, 0, 0)
        return self.add("BSLightingShaderProperty", data + struct.pack("<f", 1.0) * (kind == 1))

    def cutout(self, limit=128):
        return self.add("NiAlphaProperty", self.named("") + struct.pack("<HB", 1 << 9, limit))

    def shape(self, name, verts, tris, shader, alpha=-1, uv=None, at=(0, 0, 0), hidden=False):
        """A BSTriShape without a skin."""
        verts, tris = np.asarray(verts, "f4"), np.asarray(tris, "u2")
        row = np.zeros((len(verts), 24), "u1")
        row[:, :12] = verts.view("u1").reshape(-1, 12)
        row[:, 16:20] = np.asarray(uv if uv is not None else np.zeros((len(verts), 2)), "<f2").copy().view("u1").reshape(-1, 4)
        row[:, 20:24] = (128, 255, 128, 0)
        layout = 6 | 4 << 8 | 5 << 16 | (1 | 2 | 8) << 44
        data = row.tobytes() + tris.tobytes()
        return self.add("BSTriShape", self.placed(name, at, hidden=hidden) + struct.pack("<4f3iQ2HI", 0, 0, 0, 1, -1, shader, alpha, layout,
                                                                                            len(tris), len(verts), len(data)) + data + bytes(4))

    def skinned(self, name, verts, tris, shader, bones, lead):
        """A NiTriShape; `bones`: block numbers, `lead`: per corner which of them moves it (None: a weight that is no number)."""
        verts, tris = np.asarray(verts, "f4"), np.asarray(tris, "u2")
        data = self.add("NiTriShapeData", struct.pack("<iH2B", 0, len(verts), 0, 0) + b"\1" + verts.tobytes() + struct.pack("<HI", 1, 0) + b"\0"
                        + bytes(16) + b"\0" + bytes(8 * len(verts)) + struct.pack("<Hi", 0, -1) + struct.pack("<HIB", len(tris), 3 * len(tris), 1) + tris.tobytes())
        still = struct.pack("<9f3ff", *EYE, 0, 0, 0, 1)
        lists = b""
        for number in range(len(bones)):
            mine = [(i, 1.0 if bone is not None else float("nan")) for i, bone in enumerate(lead) if (bone or 0) == number]
            lists += still + bytes(16) + struct.pack("<H", len(mine)) + b"".join(struct.pack("<Hf", *m) for m in mine)
        skin = self.add("NiSkinData", still + struct.pack("<IB", len(bones), 1) + lists)
        instance = self.add("NiSkinInstance", struct.pack(f"<3iI{len(bones)}i", skin, -1, 0, len(bones), *bones))
        return self.add("NiTriShape", self.placed(name) + struct.pack("<2iIi", data, instance, 0, 0) + b"\0" + struct.pack("<2i", shader, -1))

    def bytes(self, root):
        kinds = sorted({kind for kind, _ in self.blocks})
        out = b"Gamebryo File Format, Version 20.2.0.7\n" + struct.pack("<IBIII", 0x14020007, 1, 12, len(self.blocks), self.stream) + b"\1\0" * 3
        out += struct.pack("<H", len(kinds)) + b"".join(struct.pack("<I", len(k)) + k.encode() for k in kinds)
        out += np.array([kinds.index(k) for k, _ in self.blocks], "<u2").tobytes() + np.array([len(d) for _, d in self.blocks], "<u4").tobytes()
        out += struct.pack("<2I", len(self.strings), max(map(len, self.strings), default=0))
        out += b"".join(struct.pack("<I", len(s)) + s.encode() for s in self.strings) + struct.pack("<I", 0)
        return out + b"".join(d for _, d in self.blocks) + struct.pack("<Ii", 1, root)


def dds(*color, size=4) -> bytes:
    """One plain colour, red green blue alpha."""
    head = struct.pack("<7I44x", 124, 0x100F, size, size, size * 4, 0, 1) + struct.pack("<2I4s5I", 32, 0x41, b"", 32, 0xFF, 0xFF00, 0xFF0000, 0xFF000000)
    return b"DDS " + head + bytes(20) + bytes(color) * size * size


def box(low, high, steps=1):
    """Corners and triangles of a box, its sides cut into `steps` along z."""
    (x, y, z), (X, Y, Z) = low, high
    verts = [(a, b, c) for c in np.linspace(z, Z, steps + 1) for a, b in ((x, y), (X, y), (X, Y), (x, Y))]
    tris = [t for s in range(steps) for i in range(4) for t in ((4 * s + i, 4 * s + (i + 1) % 4, 4 * s + 4 + i), (4 * s + (i + 1) % 4, 4 * s + 4 + (i + 1) % 4, 4 * s + 4 + i))]
    top = 4 * steps
    return np.array(verts, "f4"), np.array([*tris, (0, 2, 1), (0, 3, 2), (top, top + 1, top + 2), (top, top + 2, top + 3)])


class Files(dict):
    """A load order in memory."""

    def read(self, path):
        return self.get(path)

    has = dict.__contains__


BONES = {"NPC Pelvis [Pelv]": 60, "NPC Spine2 [Spn2]": 90, "SHIELD": 70}


def world() -> Files:
    """A skeleton, and a body that is a box: hip up to 80, chest above. Nothing else of the game."""
    files = Files()
    skeleton = Nif()
    parts = [skeleton.node(name, at=(20 if name == "SHIELD" else 0, 0, z)) for name, z in BONES.items()]
    files["meshes/actors/character/character assets/skeleton.nif"] = skeleton.bytes(skeleton.node("NPC Root", parts))
    body = Nif(LE)
    verts, tris = box((-10, -5, 40), (10, 5, 120), 8)
    # bones that stand where the skeleton has them would carry the box along: its corners are kept relative to them
    lead = [int(z > 80) for z in verts[:, 2]]
    verts[:, 2] -= np.where(verts[:, 2] > 80, 90, 60)
    bones = [body.node(name) for name in list(BONES)[:2]]
    shape = body.skinned("Body", verts, tris, body.material("textures/actors/character/male/malebody_1.dds"), bones, lead)
    data = body.bytes(body.node("Root", [*bones, shape]))
    for name in ("malebody_1", "femalebody_1"):
        files[f"meshes/actors/character/character assets/{name}.nif"] = data
    files["textures/red.dds"], files["textures/blue.dds"], files["textures/clear.dds"] = dds(200, 20, 20, 255), dds(20, 20, 200, 255), dds(200, 20, 20, 0)
    return files
