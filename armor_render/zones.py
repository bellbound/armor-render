"""Where on the body a piece sits, told from the distance to the mannequin."""
from __future__ import annotations

import numpy as np

from .model import REGIONS

ZONES = ("scalp", "face", "ears", "neck", "shoulders", "chest", "belly", "hips", "arms", "hands", "thighs", "calves", "feet",
         "back")
PER_ZONE, PER_PIECE = 160, 1200      # points compared
NEAR, NEAR_BACK = 5.0, 9.0           # a zone's point is covered by cloth this close; a cloak hangs off the back
COVERED, SHARE = 0.45, 0.2           # so much of the zone, or so much of the piece
_PLAIN = {"neck": "neck", "chest": "chest", "belly": "belly", "pelvis": "hips", "upper_arm": "arms", "forearm": "arms", "hand": "hands",
          "thigh": "thighs", "calf": "calves", "foot": "feet", "head": "scalp"}


def spread(verts: np.ndarray, tris: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Middles of triangles, spread evenly over the surface, and which triangles they are."""
    corners = verts[tris]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    if not len(area) or area.sum() <= 0:
        return np.empty((0, 3), "f4"), np.empty(0, "i8")
    mine = np.searchsorted(np.cumsum(area) / area.sum(), (np.arange(count) + 0.5) / count).clip(0, len(tris) - 1)
    return corners[mine].mean(1).astype("f4"), mine


def _zones(at: np.ndarray, normals: np.ndarray, regions: np.ndarray) -> np.ndarray:
    out = np.array([ZONES.index(_PLAIN[name]) for name in REGIONS])[regions]
    x, y, z = abs(at[:, 0]), at[:, 1], at[:, 2]
    head, trunk = regions == REGIONS.index("head"), np.isin(regions, [REGIONS.index(r) for r in ("chest", "belly")])
    out[head & (y > 2) & (z < 127.5)] = ZONES.index("face")
    out[head & (x > 4.7) & (y > -2.5) & (y < 2) & (z > 118) & (z < 124)] = ZONES.index("ears")
    out[trunk & (normals[:, 1] < -0.3)] = ZONES.index("back")
    out[(trunk | (regions == REGIONS.index("upper_arm"))) & (x > 7.5) & (z > 102)] = ZONES.index("shoulders")
    return out


class Body:
    """Points of a mannequin, so many for each zone."""

    def __init__(self, pieces):
        points, zones = [], []
        for p in pieces:
            tris = p.tris[(p.regions[p.tris] >= 0).all(1)]
            if len(tris):
                at, mine = spread(p.verts, tris, 6000)
                points.append(at)
                zones.append(_zones(at, p.normals[tris[mine]].mean(1), p.regions[tris[mine, 0]]))
        points, zones = np.concatenate(points), np.concatenate(zones)
        keep = []
        for i in range(len(ZONES)):
            if len(mine := np.flatnonzero(zones == i)):
                keep.append(mine[np.linspace(0, len(mine) - 1, min(len(mine), PER_ZONE)).astype(int)])
        keep = np.concatenate(keep)
        self.points, self.zones = points[keep], zones[keep]
        self.size = np.maximum(np.bincount(self.zones, minlength=len(ZONES)), 1)

    def places(self, pieces) -> dict[str, float]:
        """The zones a look covers, or is mostly at: the larger of both shares."""
        pieces = [p for p in pieces if not p.skin and p.material.kind != "BSEffectShaderProperty"] or [p for p in pieces if not p.skin]
        if not pieces:
            return {}
        starts = np.cumsum([0] + [len(p.verts) for p in pieces])
        at, _ = spread(np.concatenate([p.verts for p in pieces]), np.concatenate([p.tris + s for p, s in zip(pieces, starts)]), PER_PIECE)
        if not len(at):
            return {}
        far = (at ** 2).sum(1)[:, None] + (self.points ** 2).sum(1) - 2 * at @ self.points.T
        here = np.bincount(self.zones[far.argmin(1)], minlength=len(ZONES)) / len(at)
        close = far.min(0) < np.where(self.zones == ZONES.index("back"), NEAR_BACK, NEAR) ** 2
        covered = np.bincount(self.zones, close, minlength=len(ZONES)) / self.size
        return {zone: round(float(max(here[i], covered[i])), 3) for i, zone in enumerate(ZONES) if covered[i] >= COVERED or here[i] >= SHARE}
