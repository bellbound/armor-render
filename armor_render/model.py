"""What goes in (Look) and what comes out (Measurement)."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pose import Pose

REGIONS = ("head", "neck", "chest", "belly", "pelvis", "upper_arm", "forearm", "hand", "thigh", "calf", "foot")
SPOTS = ("nipple_left", "nipple_right", "genitals", "buttocks", "eyes", "mouth", "face")
# Finer parts of the body: region, seen from (front, back, or both), half (upper, lower, or both)
PARTS = {
    "neck": ("neck", "", ""), "head": ("head", "", ""), "hand": ("hand", "", ""), "foot": ("foot", "", ""),
    "upper_chest": ("chest", "front", "upper"), "breasts": ("chest", "front", "lower"), "upper_back": ("chest", "back", ""),
    "upper_belly": ("belly", "front", "upper"), "lower_belly": ("belly", "front", "lower"), "lower_back": ("belly", "back", ""),
    "crotch": ("pelvis", "front", ""), "bottom": ("pelvis", "back", ""),
    "upper_arm_upper": ("upper_arm", "", "upper"), "upper_arm_lower": ("upper_arm", "", "lower"),
    "forearm_upper": ("forearm", "", "upper"), "forearm_lower": ("forearm", "", "lower"),
    "thigh_upper": ("thigh", "", "upper"), "thigh_lower": ("thigh", "", "lower"),
    "calf_upper": ("calf", "", "upper"), "calf_lower": ("calf", "", "lower"),
}
MEASURING = 2                      # raised when a Measurement holds more than before, or other numbers
MALE, FEMALE, BOTH = 0, 1, 2
SEXES = ("male", "female")


@dataclass(frozen=True)
class Swap:
    """A texture set put on one shape of a mesh."""
    shape: str
    index: int
    textures: tuple[str | None, ...]  # the eight paths of a texture set record, relative to Data, lower case


@dataclass(frozen=True)
class Part:
    """One mesh of a look (one armor addon)."""
    mesh: str                      # relative to Data, lower case, the _1 file where there are weights
    slots: int                     # biped bits of the addon: slot 30 is bit 0
    swaps: tuple[Swap, ...] = ()


@dataclass(frozen=True)
class Look:
    """What is drawn at once. `sex` is MALE or FEMALE: the body it is drawn on. The last three change pictures only, no measurement."""
    parts: tuple[Part, ...]
    sex: int
    slots: int
    pose: Pose | None = None
    tint: tuple[float, float, float] | None = None      # the colour hair is dyed in
    figure: bool = False           # show the body from head to toe, however small the piece

    @property
    def key(self) -> str:
        """The same for the same meshes, textures and sex; the order of the parts does not matter."""
        parts = sorted(repr((p.mesh, [(s.shape, s.index, s.textures) for s in p.swaps])) for p in self.parts)
        return "mf"[self.sex] + sha256("\n".join(parts).encode()).hexdigest()[:20]

    @property
    def claimed(self) -> int:
        """The slots of the look and of all its parts."""
        slots = self.slots
        for part in self.parts:
            slots |= part.slots
        return slots


@dataclass
class Measurement:
    """Shares are 0..1."""
    geometry: int                  # hashes: same mesh
    topology: int                  # same piece, whatever body it was fitted to
    texture: int                   # same textures
    covered: dict[str, float]      # per region
    exposure: float                # bare share of the regions the piece claims
    has_physics: bool
    glows: bool = False            # built with a glowing or effect material
    bare: dict[str, float] = field(default_factory=dict)     # how much of each of SPOTS shows
    colors: list = field(default_factory=list)               # color.Color, the largest first; only with a picture
    parts: dict[str, float] = field(default_factory=dict)    # covered share per PARTS
    places: dict[str, float] = field(default_factory=dict)   # zones.ZONES it covers or sits at
    cover: dict = field(default_factory=dict)                # what lies over chest, front and back: cover.Cover.measure
    fit: dict[str, float] = field(default_factory=dict)      # cover.fit
    made: int = 0                                            # MEASURING of that day
