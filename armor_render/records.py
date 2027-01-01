"""Which meshes and textures an armor of a plugin puts on a person: `Armory(files).look("Skyrim.esm|0x12E46", FEMALE)` -> Look.

Only where the records lie is read at first; a record itself when it is asked for. A key is (defining plugin in lower case, local id)."""
from __future__ import annotations

import mmap
import re
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

from .files import WORKERS, norm
from .mesh import NothingToDraw
from .model import BOTH, FEMALE, MALE, SEXES, Look, Part, Swap
from .nif import Nif

Key = tuple[str, int]
KINDS = (b"ARMO", b"ARMA", b"TXST", b"RACE")
COMPRESSED, LOCALIZED = 0x40000, 0x80
SKYRIM = "skyrim.esm"
DEFAULT_RACE, NORD_RACE = (SKYRIM, 0x19), (SKYRIM, 0x13746)
BEASTS = ((SKYRIM, 0x13740), (SKYRIM, 0x13745))                          # Argonians, Khajiit
RACES = [{DEFAULT_RACE, NORD_RACE}, *({(SKYRIM, i)} for i in (0x13741, 0x13744, 0x13748, 0x13743, 0x13749, 0x13742, 0x13747))]
CHILD_RACE = 0x4
CHILD_WORDS = re.compile(r"child|(?<![a-z])kids?(?![a-z])|orphan|(?<![a-z])baby(?!doll)|babette|toddler|infant(?!ry)")
FLAT = 8                          # a mesh with no more corners is a triangle or a plane, put there because there has to be one


class RecordError(ValueError):
    """The armor asked for is not there; the message says what is wrong."""


@dataclass(frozen=True)
class Place:
    """Where a record lies."""
    path: object
    at: int
    size: int
    flags: int
    owners: tuple[str, ...]        # the plugins its forms count
    localized: bool

    def key(self, form: int) -> Key:
        return self.owners[min(form >> 24, len(self.owners) - 1)], form & 0xFFFFFF

    def keys(self, value: bytes) -> tuple[Key, ...]:
        return tuple(self.key(f) for (f,) in struct.iter_unpack("<I", value[:len(value) & ~3]) if f)


def text(value: bytes) -> str:
    value = bytes(value).split(b"\0", 1)[0]
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError:
        return value.decode("cp1252", "replace")


def fields(body: bytes):
    """(name, bytes) of each field of a record."""
    at, big = 0, None
    while at + 6 <= len(body):
        name, size = body[at:at + 4], int.from_bytes(body[at + 4:at + 6], "little")
        at += 6
        if big is not None:
            size, big = big, None
        if name == b"XXXX":
            big = int.from_bytes(body[at:at + 4], "little")
        else:
            yield name, body[at:at + size]
        at += size


def index(path) -> list[tuple[bytes, Key, Place]]:
    """The records of KINDS in a plugin; of a damaged one those before the damage."""
    out = []
    try:
        with open(path, "rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as d:
            if d[:4] != b"TES4":
                return out
            size, flags = struct.unpack_from("<2I", d, 4)
            masters = [text(v).lower() for name, v in fields(d[24:24 + size]) if name == b"MAST"]
            owners, at = (*masters, path.name.lower()), 24 + size
            while at + 24 <= len(d) and d[at:at + 4] == b"GRUP":
                size, kind = int.from_bytes(d[at + 4:at + 8], "little"), d[at + 8:at + 12]
                if size < 24:
                    break
                here, end = at + 24, min(at + size, len(d))
                while kind in KINDS and here + 24 <= end:
                    name, length, own, form = struct.unpack_from("<4s3I", d, here)
                    if name == kind:
                        place = Place(path, here + 24, length, own, owners, bool(flags & LOCALIZED))
                        out.append((kind, place.key(form), place))
                    here += 24 + length
                at += size
    except (OSError, ValueError, struct.error):
        pass
    return out


# --- what is read of each kind

def _swaps(value: bytes, place: Place) -> tuple:
    """Texture sets put on shapes: (shape, index, texture set)."""
    out, at = [], 4
    for _ in range(int.from_bytes(value[:4], "little")):
        size = int.from_bytes(value[at:at + 4], "little")
        name = text(value[at + 4:at + 4 + size])
        form, number = struct.unpack_from("<Ii", value, at + 4 + size)
        at += 12 + size
        if form:
            out.append((name, number, place.key(form)))
    return tuple(out)


def _rendered(value: bytes, place: Place) -> Key | None:
    """Devious Devices: the item in the inventory names the armor that is worn in the property `deviceRendered` of its script."""
    at = 0

    def take(form):
        nonlocal at
        got = struct.unpack_from("<" + form, value, at)
        at += struct.calcsize("<" + form)
        return got if len(got) > 1 else got[0]

    def string():
        nonlocal at
        size = take("H")
        at += size
        return text(value[at - size:at]).lower()

    def item(kind):
        if kind == 1:
            return take("II")[layout == 2]
        return string() if kind == 2 else take("B" if kind == 5 else "I")

    try:
        version, layout, count = take("hhH")
        for _ in range(count):
            string()
            if version >= 4:
                take("B")
            for _ in range(take("H")):
                name, kind = string(), take("B")
                if version >= 4:
                    take("B")
                found = [item(kind - 10) for _ in range(take("I"))] if kind > 10 else item(kind) if kind else None
                if kind == 1 and found and name == "devicerendered":
                    return place.key(found)
    except struct.error:
        pass                       # a damaged script costs the link, not the armor
    return None


def _armor(found, place: Place) -> dict:
    out = {"editor_id": "", "name": b"", "slots": 0, "addons": (), "template": None, "rendered": None}
    for name, v in found:
        if name == b"EDID": out["editor_id"] = text(v)
        elif name == b"FULL": out["name"] = bytes(v)
        elif name in (b"BOD2", b"BODT"): out["slots"] = int.from_bytes(v[:4], "little")
        elif name == b"MODL": out["addons"] += place.keys(v[:4])
        elif name == b"TNAM": out["template"] = next(iter(place.keys(v[:4])), None)
        elif name == b"VMAD": out["rendered"] = _rendered(v, place)
    return out


def _addon(found, place: Place) -> dict:
    """`models`, `swaps` and `weights` are (male, female)."""
    out = {"races": (), "slots": 0, "models": ["", ""], "swaps": [(), ()], "weights": (False, False)}
    for name, v in found:
        if name in (b"BOD2", b"BODT"): out["slots"] = int.from_bytes(v[:4], "little")
        elif name in (b"RNAM", b"MODL"): out["races"] += place.keys(v[:4])
        elif name in (b"MOD2", b"MOD3"): out["models"][name == b"MOD3"] = text(v)
        elif name in (b"MO2S", b"MO3S"): out["swaps"][name == b"MO3S"] = _swaps(v, place)
        elif name == b"DNAM" and len(v) >= 4: out["weights"] = bool(v[2] & 2), bool(v[3] & 2)
    return out


def _textures(found, place: Place) -> dict:
    out = [None] * 8
    for name, v in found:
        if name[:3] == b"TX0" and 48 <= name[3] < 56:
            out[name[3] - 48] = text(v) or None
    return {"textures": tuple(out)}


def _race(found, place: Place) -> dict:
    out = {"editor_id": "", "skeletons": [], "flags": 0, "skin": None}
    for name, v in found:
        if name == b"EDID": out["editor_id"] = text(v)
        elif name == b"DATA" and len(v) >= 36: out["flags"] = int.from_bytes(v[32:36], "little")
        elif name == b"ANAM": out["skeletons"].append(text(v).lower().replace("\\", "/"))
        elif name == b"WNAM": out["skin"] = next(iter(place.keys(v[:4])), None)
    return out


READERS = {b"ARMO": _armor, b"ARMA": _addon, b"TXST": _textures, b"RACE": _race}


def below(top: str, path: str | None) -> str | None:
    """A path of a record, relative to Data."""
    if not path:
        return None
    path = norm(path).removeprefix("data/")
    return path if path.startswith(top + "/") else f"{top}/{path}"


class Armory:
    def __init__(self, files):
        """`files`: a files.Files."""
        self.files = files
        self.found: dict[bytes, dict[Key, Place]] = {kind: {} for kind in KINDS}
        with ThreadPoolExecutor(WORKERS) as pool:
            for records in pool.map(index, files.plugins):           # in load order: the last one wins
                for kind, key, place in records:
                    self.found[kind][key] = place
        self.read = lru_cache(4096)(self._read)
        races = {key: self.read(b"RACE", key) for key in self.found[b"RACE"]}
        people = {k for k, r in races.items() if any("actors/character/" in s for s in r["skeletons"])}
        self.children = {k for k in people if races[k]["flags"] & CHILD_RACE or "Child" in races[k]["editor_id"]}
        self.people = people - self.children
        self.child_skins = {races[k]["skin"] for k in self.children} - {races[k]["skin"] for k in self.people}
        self.tiers = [*RACES, *({k} for k in sorted(self.people - set(BEASTS))), *({k} for k in BEASTS)]

    def _read(self, kind: bytes, key: Key | None) -> dict | None:
        place = self.found[kind].get(key)
        if place is None:
            return None
        with open(place.path, "rb") as file:
            file.seek(place.at)
            body = file.read(place.size)
        try:
            body = zlib.decompress(body[4:]) if place.flags & COMPRESSED else body
            return READERS[kind](fields(body), place)
        except (zlib.error, struct.error, IndexError) as error:
            raise RecordError(f"{key[0]}|0x{key[1]:X} is damaged: {error}") from error

    def look(self, piece: str, sex: int | None = None) -> Look:
        """`piece`: "Plugin.esp|0x12345", the id without its first two digits. `sex`: default is the one the armor has a mesh of its own for, women first."""
        key = self.key(piece)
        if key not in self.found[b"ARMO"]:
            known = any(p.name.lower() == key[0] for p in self.files.plugins)
            raise RecordError(f"{piece}: " + ("the plugin has no such armor" if known else "the plugin is not in the load order"))
        slots, sexes, female = self.worn(key)
        if sex is None:
            sex = FEMALE if FEMALE in sexes or female else MALE if MALE in sexes or BOTH in sexes else FEMALE
        parts = sexes.get(sex) or sexes.get(BOTH)
        if not parts:
            raise NothingToDraw(f"{piece} has no mesh for a {SEXES[sex]} body")
        if not (shown := tuple(p for p in parts if not self.empty(p.mesh))):
            raise NothingToDraw(f"{piece}: mesh empty")
        return Look(shown, sex, slots)

    @staticmethod
    def key(piece: str) -> Key:
        plugin, bar, number = piece.strip().rpartition("|")
        try:
            return plugin.strip().lower(), int(number, 16) & 0xFFFFFF if bar and plugin else int("")
        except ValueError:
            raise RecordError(f'{piece!r}: an armor is named like "Skyrim.esm|0x12E46"') from None

    def worn(self, key: Key) -> tuple[int, dict[int, tuple[Part, ...]], bool]:
        """(slots, {sex: parts}, whether there is a mesh for women). BOTH: the same on both. Raises NothingToDraw with the reason."""
        armor = self.read(b"ARMO", key)
        source_key, source = self.source(key)
        slots = source["slots"]
        try:
            self.no_child(armor)
            sexes, female = self._parts(source_key, source)
        except NothingToDraw as error:
            other = armor["rendered"]
            if other not in self.found[b"ARMO"] or "child" in str(error):
                raise
            other_key, other_source = self.source(other)
            sexes, female = self._parts(other_key, other_source)
            slots = self.read(b"ARMO", other)["slots"] or slots
        return slots, sexes, female

    def source(self, key: Key) -> tuple[Key, dict]:
        """The game takes the meshes from the template."""
        seen = {key}
        while (up := self.read(b"ARMO", key)["template"]) and up in self.found[b"ARMO"] and up not in seen:
            seen.add(up)
            key = up
        return key, self.read(b"ARMO", key)

    def no_child(self, armor: dict, meshes=()) -> None:
        if CHILD_WORDS.search(" ".join((armor["editor_id"], text(armor["name"]), *meshes)).lower()):
            raise NothingToDraw("a child's clothes")

    def _parts(self, key: Key, armor: dict) -> tuple[dict[int, tuple[Part, ...]], bool]:
        addons = [a for k in dict.fromkeys(armor["addons"]) if (a := self.read(b"ARMA", k)) and any(a["models"])]
        if not addons:
            raise NothingToDraw("the armor has no mesh")
        grown = [a for a in addons if not (races := set(a["races"])) & self.children or races & self.people - {DEFAULT_RACE}]
        if not grown or key in self.child_skins:
            raise NothingToDraw("a child's clothes")
        choices = [fitting for races in self.tiers if (fitting := [a for a in grown if races & set(a["races"])])]
        if not choices:
            raise NothingToDraw("the armor is for creatures only")
        # some armors bring bare feet for everyone and the clothes for one race
        bare = lambda addon: all("character assets" in m.lower() for m in addon["models"] if m)
        fitting = next((c for c in choices if not all(map(bare, c))), choices[0])
        sexes = {}
        for sex in (MALE, FEMALE):
            if parts := tuple(dict.fromkeys(p for a in fitting if (p := self._part(a, sex)))):
                sexes[sex] = parts
        self.no_child(armor, [p.mesh for parts in sexes.values() for p in parts])
        if len(sexes) == 2 and sexes[MALE] == sexes[FEMALE]:
            sexes = {BOTH: sexes[MALE]}
        return sexes, any(a["models"][FEMALE] for a in fitting)

    def _part(self, addon: dict, sex: int) -> Part | None:
        if sex == FEMALE and not addon["models"][FEMALE]:
            sex = MALE                                  # women wear the men's mesh when there is no other
        mesh = below("meshes", addon["models"][sex])
        if not mesh:
            return None
        if addon["weights"][sex]:                       # the one at full weight
            base = re.sub(r"(_[01])?\.nif$", "", mesh)
            mesh = next((m for m in (f"{base}_1.nif", mesh, f"{base}_0.nif") if self.files.has(m)), mesh)
        swaps = [Swap(shape, number, tuple(below("textures", t) for t in found["textures"]))
                 for shape, number, key in addon["swaps"][sex] if (found := self.read(b"TXST", key))]
        return Part(mesh, addon["slots"], tuple(swaps))

    def empty(self, mesh: str) -> bool:
        """Whether there is nothing to see in it. What cannot be read is not empty: drawing it says why."""
        try:
            return sum(len(s.verts) for s in Nif(self.files.read(mesh)).shapes if not s.hidden) <= FLAT
        except Exception:
            return False
