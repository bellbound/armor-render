"""What lies over chest, crotch and bottom: loose or tight, how much shines through, and how easily it swings aside.

Three places count, by the spots of the skin's texture: `chest` (nipples), `front` (genitals) and `back` (buttocks)."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from .mesh import Dressed, Piece, region_of, sound
from .model import REGIONS
from .zones import spread

LOOSE = 101                      # in the picture of numbers: cloth that swings (draw.PIECE: the rest of the piece)
PLACES = {"chest": (0, (1, 2)), "front": (0, (3,)), "back": (1, (4,))}      # view, spots
OPAQUE, ANY = 0.9, 0.08          # what lets less through than this hides, what lets nearly all through is not there
TIGHT = 1.0                      # so close to the skin, in the game's units (1.4 cm)
BODY = [REGIONS.index(r) for r in ("chest", "belly", "pelvis", "upper_arm", "thigh", "calf")]
SWINGS = {"side_30": 30, "side_50": 50, "side_70": 70, "twirl_60": 60}      # degrees from straight down that the cloth is pulled to
_CORNERS = np.array([(a, b, 1 - a - b) for a in np.linspace(0, 1, 7) for b in np.linspace(0, 1, 7) if a + b <= 1.001])
ENOUGH = 0.2                     # so much of a place loose cloth has to cover to be swung


def swinging(piece: Piece) -> np.ndarray | None:
    """Per corner whether a bone with cloth physics moves it more than the skeleton does."""
    rig, raw = piece.rig, piece.raw
    if not rig or piece.skin or raw.binds is None or raw.joints.max() >= len(raw.bones):
        return None
    moving = {*rig.bones[:len(rig.mass)], *rig.carried}
    loose = np.array([bone.lower() in moving for bone in raw.bones])
    out = (sound(raw.weights) * loose[raw.joints]).sum(1) > 0.5
    return out if out.any() else None


def pull(name: str):
    """To the left as in a quick step aside, or away from the middle of the body as in a turn."""
    way, degrees = name.split("_")[0], SWINGS[name]
    strength = math.tan(math.radians(degrees))

    def swing(places: np.ndarray) -> np.ndarray:
        out = np.zeros_like(places)
        if way == "side":
            out[0] = strength
        else:
            out[:2] = places[:2] / np.maximum(np.linalg.norm(places[:2], axis=0), 1e-6) * strength
        return out
    return swing


class Cover:
    def __init__(self, renderer):
        self.renderer, self.bare, self.swung = renderer, {}, {}

    def numbers(self, dressed: Dressed, ready: dict, solid: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
        """Per view and point: the region (or piece, or loose cloth), and the spot."""
        both = np.stack(np.split(self.renderer.numbers(dressed, ready, solid=solid), 2, axis=1))
        return both[..., 0], both[..., 1]

    def spots(self, sex: int, look) -> dict[str, np.ndarray]:
        """Where on the picture each place of the bare body is."""
        if sex not in self.bare:
            _, spot = self.numbers(Dressed(look, [], self.renderer.fitting.mannequin(sex), False), {})
            self.bare[sex] = {name: np.isin(spot[view], which) for name, (view, which) in PLACES.items()}
        return self.bare[sex]

    def shown(self, dressed: Dressed, ready, where, solid: float = 0.5) -> dict[str, float]:
        """How much of each place is bare skin."""
        region, _ = self.numbers(dressed, ready, solid)
        return {name: round(float((region[PLACES[name][0]][at] < 16).mean()), 3) if at.any() else 0.0 for name, at in where.items()}

    def measure(self, dressed: Dressed, ready: dict) -> dict:
        """Shares per place. any, opaque: bare, with what lets light through counted as there, or as a hole.
        loose: under swinging cloth; only with such cloth. under: bare without it. swung: bare per swing; `still`: without one."""
        if dressed.alone:
            return {}
        sex, fitting = dressed.look.sex, self.renderer.fitting
        where = self.spots(sex, dressed.look)
        out = {"any": self.shown(dressed, ready, where, ANY), "opaque": self.shown(dressed, ready, where, OPAQUE)}
        marks = [swinging(p) for p in dressed.pieces]
        if not any(m is not None for m in marks):
            return out
        marked = replace(dressed, pieces=[p if m is None else replace(p, loose=m) for p, m in zip(dressed.pieces, marks)])
        region, _ = self.numbers(marked, ready)
        out["loose"] = {name: round(float((region[PLACES[name][0]][at] == LOOSE).mean()), 3) for name, at in where.items() if at.any()}
        if max(out["loose"].values()) < ENOUGH:
            return out
        held = [p if m is None else replace(p, tris=p.tris[~m[p.tris].any(1)]) for p, m in zip(dressed.pieces, marks)]
        out["under"] = self.shown(replace(dressed, pieces=[p for p in held if len(p.tris)]), ready, where)
        mesh = sex, tuple(sorted(part.mesh for part in dressed.look.parts))
        if mesh not in self.swung:           # recolours swing alike
            skeleton = fitting.skeleton(sex)
            at_rest = lambda swing: replace(dressed, pieces=fitting.settled(dressed, skeleton, {}, {}, swing))
            self.swung[mesh] = {"still": self.shown(at_rest(None), ready, where)}
            self.swung[mesh] |= {name: self.shown(at_rest(pull(name)), ready, where) for name in SWINGS}
        out["swung"] = self.swung[mesh]
        return out


def arch(pieces: list[Piece]) -> float | None:
    """How high the sole rises between heel and ball. The heel itself says little: most meshes stand on the ground with the foot already tilted."""
    foot = REGIONS.index("foot")
    solid = [p for p in pieces if not p.skin and p.material.kind != "BSEffectShaderProperty"]
    shoes = [p.verts[p.tris] for p in solid if any(region_of(b) == foot for b in p.raw.bones)]
    if not shoes:
        return None
    triangles = np.concatenate(shoes)
    side = 1 if (triangles[:, :, 0].mean(1) > 0).mean() > .3 else -1
    t = triangles[(triangles[:, :, 0] * side).min(1) > 0]
    if not len(t):
        return 0.0
    ground = t[:, :, 2].min()
    if ground > 1:                         # no sole: greaves, or a boot without a foot
        return 0.0
    points = np.einsum("kb,tbd->tkd", _CORNERS, t[t[:, :, 2].min(1) < ground + 16]).reshape(-1, 3)
    points = points[points[:, 2] < ground + 14]
    stands = points[points[:, 2] < ground + 1.2, 1]
    bins = np.digitize(points[:, 1], np.linspace(stands.min(), stands.max(), 25))
    lowest = [points[bins == i, 2].min() - ground for i in range(3, 21) if (bins == i).any()]
    return float(max(lowest, default=0.0))


def fit(dressed: Dressed, body: list[Piece]) -> dict[str, float]:
    """`tight`: share of the cloth on trunk and limbs that lies on the skin; `off`: how far the middle of it is away; `arch`: see there."""
    out = {}
    cloth = [p for p in dressed.pieces if not p.skin and p.material.kind != "BSEffectShaderProperty"]
    if dressed.alone or not cloth:
        return out
    if (gap := arch(cloth)) is not None:
        out["arch"] = round(gap, 2)
    skin = np.concatenate([p.verts for p in body])
    regions = np.concatenate([p.regions for p in body])
    starts = np.cumsum([0] + [len(p.verts) for p in cloth])
    at, _ = spread(np.concatenate([p.verts for p in cloth]), np.concatenate([p.tris + s for p, s in zip(cloth, starts)]), 1500)
    if not len(at):
        return out
    away, near = cKDTree(skin).query(at)
    mine = np.isin(regions[near], BODY)
    if mine.sum() >= 100:
        out |= {"tight": round(float((away[mine] < TIGHT).mean()), 3), "off": round(float(np.median(away[mine])), 2)}
    return out
