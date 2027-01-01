"""How much bare skin a look leaves, and the hashes that tell which looks are the same mesh, the same piece, the same textures."""
from __future__ import annotations

import hashlib

import numpy as np

from .mesh import Dressed, Piece, bit, texture_path
from .model import MEASURING, PARTS, REGIONS, SPOTS, Measurement

CLAIMS = {30: ("head",), 31: ("head",), 41: ("head",), 44: ("head",), 45: ("neck",), 33: ("hand",), 34: ("forearm",), 37: ("foot",), 38: ("calf",),
          32: ("chest", "belly", "pelvis", "upper_arm", "thigh"), 46: ("chest",), 56: ("chest",), 49: ("pelvis",), 52: ("pelvis",)}
OWN_EMIT, GLOW_MAP = 1 << 22, 1 << 6     # bits of a lighting shader's two flag words
ENOUGH = 0.05                    # covering more than this of a region claims it too


def claimed(slots: int, covered: dict[str, float]) -> set[str]:
    out = {region for slot, regions in CLAIMS.items() if slots & bit(slot) for region in regions}
    return out | {region for region, share in covered.items() if share > ENOUGH}


def glows(piece: Piece) -> bool:
    """Its material gives light of its own: an effect, or a glow map or own light that is switched on."""
    m = piece.material
    if piece.stand or piece.skin:
        return False
    if m.kind == "BSEffectShaderProperty":
        return m.alpha > 0.05
    lit = m.type == 2 and m.flags2 & GLOW_MAP and m.textures[2] or m.flags1 & OWN_EMIT
    return bool(lit) and max(m.emit) > 0.1


def spots_shown(bare: np.ndarray, seen: np.ndarray) -> dict[str, float]:
    """From the numbers of the shader: both nipples, genitals on the body's skin, buttocks, genitals as a shape of their own
    (not every body has one: either counts), eyes, mouth, rest of the face."""
    count = lambda some, i: float(some[i] + (some[5] + some[6] if i == 7 else 0))
    share = [round(min(count(seen, i) / max(count(bare, i), 1), 1.0), 3) for i in range(8)]
    return dict(zip(SPOTS, (share[0], share[1], max(share[2], share[4]), share[3], *share[5:])))


def parts_covered(bare: np.ndarray, seen: np.ndarray) -> dict[str, float]:
    """From points by view, half and region."""
    out = {}
    for name, (region, view, half) in PARTS.items():
        at = ({"front": 0, "back": 1}.get(view, slice(None)), {"lower": 0, "upper": 1}.get(half, slice(None)), REGIONS.index(region))
        out[name] = round(1 - min(float(seen[at].sum()) / max(float(bare[at].sum()), 1), 1.0), 3)
    return out


def measurement(dressed: Dressed, bare: np.ndarray, seen: np.ndarray, bare_spots: np.ndarray, spots: np.ndarray,
                bare_parts: np.ndarray, parts: np.ndarray) -> Measurement:
    """From the counted points per region, without and with the armor."""
    share = np.where(bare > 0, 1 - np.minimum(seen / np.maximum(bare, 1), 1), 0)
    covered = {region: float(share[i]) for i, region in enumerate(REGIONS)}
    mine = claimed(dressed.look.claimed, covered)
    count = [i for i, region in enumerate(REGIONS) if region in mine]
    area = float(bare[count].sum()) if count and not dressed.alone else 0.0
    exposure = float((bare[count] * (1 - share[count])).sum() / area) if area else 0.0
    out = Measurement(*hashes(dressed.pieces), covered, exposure, dressed.physics, any(map(glows, dressed.pieces)), places=dressed.places, made=MEASURING)
    if not dressed.alone:
        out.bare, out.parts = spots_shown(bare_spots, spots), parts_covered(bare_parts, parts)
    return out


def digest(*parts: bytes) -> bytes:
    out = hashlib.blake2b(digest_size=8)
    for part in parts:
        out.update(len(part).to_bytes(8, "little"))
        out.update(part)
    return out.digest()


def rounded(values: np.ndarray, step: float) -> bytes:
    """Whole numbers of steps: the same bytes on every machine."""
    return np.rint(np.nan_to_num(values.astype("f8")) / step).astype("<i8").tobytes()


def triangles(tris: np.ndarray) -> bytes:
    """Independent of the order of the triangles and of the corner each one starts with."""
    first = tris.argmin(1)
    turned = np.stack([np.take_along_axis(tris, ((first + i) % 3)[:, None], 1)[:, 0] for i in range(3)]).astype("<u8")
    return np.sort(turned[0] << 42 | turned[1] << 21 | turned[2]).astype("<u8").tobytes()


def hashes(pieces: list[Piece]) -> tuple[int, int, int]:
    """(geometry, topology, texture) over the shapes that are not skin; over all when there is nothing else."""
    pieces = [p for p in pieces if not p.skin] or pieces
    geometry, topology, texture = [], [], []
    for p in pieces:
        tris = triangles(p.raw.tris)
        geometry.append(digest(rounded(p.raw.verts, 0.01), tris))
        topology.append(digest(tris, rounded(p.raw.uv, 0.001)))
        texture.append(digest(*(texture_path(t).encode() for t in p.material.textures)))
    return tuple(int.from_bytes(digest(*sorted(part)), "little") for part in (geometry, topology, texture))
