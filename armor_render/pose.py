"""Poses from Skyrim's animation files (.hkx): `find("poses/stand.hkx@2.5")` -> [Pose], `bones(pose, files)` -> how each bone is turned."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .files import stamp
from .model import Look
from .pynifly import anim_skyrim as hkx

ORDER = "meshes/actors/character/character assets/skeleton.hkx"      # names the bones of files that only number them


class PoseError(ValueError):
    """There is no such pose, or it cannot be read; the message says which."""


@dataclass(frozen=True)
class Pose:
    path: str
    at: float | None = None      # seconds; None: the middle of a moving one
    stamp: tuple = ()            # of the file, so that whoever keeps pictures sees a changed one

    @property
    def name(self) -> str:
        return Path(self.path).stem + ("" if self.at is None else f"@{self.at:g}")


def posed(look: Look, pose: Pose) -> Look:
    return replace(look, pose=pose)


def natural(path: Path) -> list:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.stem.lower())]


def find(text: str, folder: Path | None = None) -> list[Pose]:
    """A file or a folder of them. `@2.5`: that second. With a `folder` of packs also names in it: `pack`, `pack/pose`, `pose`; `*` is anything."""
    text, at = (m[1], float(m[2])) if (m := re.fullmatch(r"(.+)@(\d+(?:\.\d+)?)", text)) else (text, None)
    given = Path(text)
    if given.is_dir():
        files = list(given.rglob("*.hkx"))
    elif given.is_file():
        files = [given]
    else:
        name = text.replace("\\", "/").strip("/").removesuffix(".hkx")
        if folder is None or not name or given.is_absolute() or ".." in name.split("/"):
            raise PoseError(f"no pose file: {text}")
        name = name.replace("[", "[[]")                 # a bracket in a name is no pattern
        files = [*folder.rglob(f"{name}.hkx"), *(p for d in folder.glob(name) if d.is_dir() for p in d.rglob("*.hkx"))]
    files = sorted({p for p in files if not p.stem.lower().startswith("fnis_")}, key=lambda p: (str(p.parent), natural(p)))
    if not files:
        packs = ", ".join(sorted(p.name for p in folder.glob("*") if p.is_dir())) if folder else ""
        raise PoseError(f"no pose in {text}" + (f"; packs in {folder}: {packs or 'none'}" if folder else ""))
    return [Pose(str(p.resolve()), at, stamp(p)) for p in files]


def _tagged(root):
    """Havok's other text format, which PyNifly does not read; the packed data in it is the same."""
    of = {o.get("id"): o for o in root.iter("object")}
    main = next((o for o in of.values() if o.get("type") == "hkaSplineCompressedAnimation"), None)
    if main is None:
        raise PoseError("no animation we can read")
    fields = {f.get("name"): f for f in main}
    number = lambda name: int(fields[name].text)
    numbers = lambda name: [int(n, 0) for n in " ".join(fields[name].itertext()).split()]
    out = hkx.AnimationData(num_tracks=number("numberOfTransformTracks"), num_frames=number("numFrames"))
    seconds = re.search(r"x([0-9a-f]{8})", fields["duration"].text)
    out.duration = float(np.frombuffer(bytes.fromhex(seconds[1]), ">f4")[0]) if seconds else float(fields["duration"].text)
    for track in fields["annotationTracks"].iter("ref"):
        name = of[track.text.strip()].find("string[@name='trackName']")
        out.bone_names.append(name.text if name is not None else "")
    out.tracks = hkx._decompress_spline(bytes(n & 255 for n in numbers("data")), out.num_tracks, out.num_frames, number("numBlocks"),
                                        number("maxFramesPerBlock"), numbers("blockOffsets"), number("maskAndQuantizationSize"))
    return out


def animation(path: str) -> hkx.AnimationData:
    """All frames of a file."""
    with open(path, "rb") as file:
        tagged = b"<hktagfile" in file.read(300)
    return _tagged(ET.parse(path).getroot()) if tagged else hkx.load_skyrim_animation(path)


def _matrix(move, turn, scale) -> np.ndarray:
    """A bone of the game has one size for all directions: a lopsided one is a leftover of the author's export."""
    scale = scale[0] if np.ptp(scale) < 0.02 else 1.0
    x, y, z, w = np.asarray(turn, "f8") / max(np.linalg.norm(turn), 1e-9)
    out = np.eye(4)
    out[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * scale
    out[:3, 3] = move
    return out


def bones(pose: Pose, files) -> dict[str, np.ndarray]:
    """{bone in lower case: its place seen from the bone above it} at the moment of the pose."""
    try:
        found = animation(pose.path)
        names = found.bone_names
        if not any(names):
            order = hkx._parse_skeleton_hkx(files.read(ORDER) or b"").bones
            if not order:
                raise PoseError(f"no skeleton to name the bones: {ORDER}")
            # some packs bring more tracks than the skeleton has bones: those move nothing
            names = [order[i] if i < len(order) else "" for i in found.track_to_bone_indices or range(found.num_tracks)]
    except PoseError:
        raise
    except Exception as error:
        raise PoseError(f"{Path(pose.path).name}: {error}") from error
    last = found.num_frames - 1
    frame = last // 2 if pose.at is None else min(round(pose.at / max(found.duration, 1e-6) * last), last)
    pick = lambda values: values[min(frame, len(values) - 1)]
    out = {name.lower(): _matrix(pick(t.translations), pick(t.rotations), pick(t.scales)) for name, t in zip(names, found.tracks) if name}
    if not all(np.isfinite(m).all() for m in out.values()):
        raise PoseError(f"{Path(pose.path).name}: broken numbers")
    return out
