"""Which file wins: a Mod Organizer instance or plain mod folders over the game's Data. Reads only, keeps nothing open.

    files = Files.instance("D:/MO2/Skyrim")                 # or Files.folders([mod], "D:/Steam/.../Data")
    files.plugins                          every enabled plugin in load order, the last one wins
    files.read("textures/a.dds")           bytes or None: loose before archives, a later mod before an earlier one

Paths are relative to Data; case and slashes do not matter. A Files can be pickled and handed to worker processes."""
from __future__ import annotations

import html
import os
import re
import stat
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lz4.frame

WORKERS = max(1, min(12, (os.cpu_count() or 2) // 2))
KINDS = ("meshes", "textures", "strings")          # the folders that are looked up
PLUGINS = (".esm", ".esp", ".esl")
DLC = ("hearthfires.esm", "dragonborn.esm", "dawnguard.esm")
OFFICIAL = ("skyrim.esm", "update.esm", "dawnguard.esm", "hearthfires.esm", "dragonborn.esm", "skyrimvr.esm")


def norm(path) -> str:
    return re.sub("/+", "/", str(path).replace("\\", "/")).lower().strip("/ \0")


def inside(folder: Path, name: str) -> Path | None:
    """folder/name, unless that leaves the folder or is no file."""
    path = (folder / name).resolve()
    return path if path.is_relative_to(folder.resolve()) and path.is_file() else None


class Archive:
    """A Skyrim .bsa, version 104 or 105."""

    def __init__(self, path):
        self.path = Path(path)
        self.files: dict[str, tuple[int, int]] = {}
        with open(self.path, "rb") as f:
            head = f.read(36)
            if len(head) < 36:
                raise ValueError(f"{self.path.name}: not a Skyrim archive")
            magic, self.version, _, flags, folders, count, folder_names, names, _ = struct.unpack("<4s8I", head)
            if magic != b"BSA\0" or self.version not in (104, 105):
                raise ValueError(f"{self.path.name}: not a Skyrim archive")
            self.packed, self.named = flags >> 2 & 1, flags >> 8 & 1
            row = 24 if self.version == 105 else 16
            heads = f.read(row * folders)
            body = f.read(folder_names + folders + 16 * count)
            text = f.read(names).split(b"\0")
        at = n = 0
        for i in range(folders):
            size = struct.unpack_from("<I", heads, i * row + 8)[0]
            end = at + 1 + body[at]
            folder = norm(body[at + 1:end - 1].decode("cp1252", "replace"))
            at = end + 16 * size
            if folder.split("/", 1)[0] in KINDS:
                for (_, length, offset), name in zip(struct.iter_unpack("<QII", body[end:at]), text[n:n + size]):
                    self.files[f"{folder}/{name.decode('cp1252', 'replace').lower()}"] = offset, length
            n += size

    def read(self, name: str) -> bytes:
        offset, size = self.files[name]
        with open(self.path, "rb") as f:
            f.seek(offset)
            data = f.read(size & 0x3FFFFFFF)
        if self.named:
            data = data[1 + data[0]:]
        if self.packed ^ (size >> 30 & 1):
            data = lz4.frame.decompress(data[4:]) if self.version == 105 else zlib.decompress(data[4:])
        return data


def _archive(path):
    try:
        return Archive(path)
    except (ValueError, OSError, struct.error, IndexError):
        return None


def stamp(path) -> tuple[int, int] | None:
    """Changes when a file does, or what lies directly in a folder; None: not there."""
    try:
        s = os.stat(path)
    except OSError:
        return None
    return s.st_mtime_ns, 0 if stat.S_ISDIR(s.st_mode) else s.st_size


def tops(folder, kinds=KINDS) -> tuple[str, ...]:
    """What the game reads of the things at the top of a mod."""
    try:
        with os.scandir(folder) as found:
            return tuple(sorted(e.name for e in found if e.name.lower() in kinds or e.name.lower().endswith((*PLUGINS, ".bsa"))))
    except OSError:
        return ()


def _walk(folder, kinds=KINDS, stamps: dict | None = None) -> dict[str, str]:
    """{normalised path: path below the folder} of what the game reads there; `stamps` gets those of the folders."""
    out, start = {}, len(str(folder)) + 1
    try:
        tops = list(os.scandir(folder))
    except OSError:
        return out
    for top in tops:
        if top.is_dir():
            if top.name.lower() in kinds:
                for at, _, names in os.walk(top.path):
                    if stamps is not None:
                        stamps[at] = stamp(at)
                    below = at[start:].replace("\\", "/")
                    out.update((f"{below}/{n}".lower(), f"{below}/{n}") for n in names)
        elif top.name.lower().endswith((*PLUGINS, ".bsa")):
            out[top.name.lower()] = top.name
    return out


def _lines(path) -> list[str]:
    if not path.exists():
        return []
    return [s for line in path.read_text("utf-8-sig", errors="replace").splitlines() if (s := line.strip())]


def _is_master(path) -> bool:
    with open(path, "rb") as f:
        head = f.read(12)
    return path.suffix.lower() in (".esm", ".esl") or len(head) == 12 and bool(head[8] & 1)


def _after_masters(plugins) -> list[Path]:
    """Every plugin behind those it needs."""
    by, out = {p.name.lower(): p for p in plugins}, {}

    def add(name, path):
        if name not in out:
            out[name] = path
            with open(path, "rb") as f:
                head = f.read(24)
                needed = f.read(int.from_bytes(head[4:8], "little")) if head[:4] == b"TES4" else b""
            for master in re.findall(rb"MAST..([^\0]+)\0", needed, re.S):
                master = master.decode("cp1252", "replace").lower()
                if master in by:
                    add(master, by[master])
            out[name] = out.pop(name)

    for name, path in by.items():
        add(name, path)
    return list(out.values())


def ini_value(text) -> str:
    """A value of a Qt ini file."""
    if text.startswith("@ByteArray("):
        text = text[11:-1]
    return text.strip('"').replace("\\\\", "\\")


class Files:
    def __init__(self, layers, data, order=None, base_archives=(), unbuilt=False):
        """`layers`: folders, the first one wins, `data` below all. `order`: plugin names; None: the masters, then the layers' own.
        `unbuilt`: what BodySlide would still have to build is read from its own shapes."""
        self.data = Path(data)
        self.layers = [*(Path(p) for p in layers), self.data]
        self.loose: dict[str, tuple[int, str]] = {}
        self.stamps: dict[str, tuple[int, int] | None] = {}         # of every folder that was looked through
        with ThreadPoolExecutor(WORKERS) as pool:
            kinds = (*KINDS, "calientetools") if unbuilt else KINDS
            walked = list(pool.map(lambda folder: _walk(folder, kinds, self.stamps), self.layers))
            for i in range(len(self.layers) - 1, -1, -1):
                self.loose.update((name, (i, real)) for name, real in walked[i].items())
            if guess := order is None:
                own = {n for files in walked[:-1] for n in files if n.endswith(PLUGINS)}
                order = [*OFFICIAL, *sorted(own - set(OFFICIAL))]
            plugins = [p for name in dict.fromkeys(norm(n) for n in order) if (p := self.path(name))]
            if guess:
                plugins = _after_masters(plugins)
            if (self.data.parent / "SkyrimVR.exe").exists():
                plugins = _vr_order(plugins)
            masters = dict(zip(plugins, pool.map(_is_master, plugins)))
            self.plugins = sorted(plugins, key=lambda p: not masters[p])
            base = list(base_archives) or [n for n in sorted(walked[-1]) if re.match(r"skyrim - .*\.bsa$", n)]
            own = [name for p in self.plugins for name in (f"{p.stem}.bsa", f"{p.stem} - Textures.bsa")]
            paths = [self.path(n) for n in dict.fromkeys(norm(n) for n in (*base, "Skyrim_VR - Main.bsa", *own))]
            self.archives = [a for a in pool.map(_archive, filter(None, paths)) if a]
        self.packed = {name: i for i, archive in enumerate(self.archives) for name in archive.files}
        if unbuilt:
            self._unbuilt()

    def _unbuilt(self):
        """Many mods come without meshes: BodySlide makes them from its shapes. The shape itself is close enough to look at."""
        for osp in [n for n in self.loose if n.endswith(".osp")]:
            for one in re.split(r"<SliderSet\b", self.read(osp).decode("utf-8", "replace"))[1:]:
                said = {k: norm(html.unescape(v)) for k, v in re.findall(r"<(\w+)[^>]*>([^<]*)</\1>", one[:2000])}
                folder = said.get("DataFolder") or said.get("SetFolder", "")
                source = self.loose.get(f"calientetools/bodyslide/shapedata/{folder}/{said.get('SourceFile', '')}")
                target = f"{said.get('OutputPath', '')}/{said.get('OutputFile', '')}"
                if source:
                    for mesh in (f"{target}_1.nif", f"{target}_0.nif", f"{target}.nif"):
                        if not self.has(mesh):
                            self.loose[mesh] = source

    @classmethod
    def instance(cls, folder, profile: str | None = None) -> Files:
        """A Mod Organizer instance as one of its profiles sees it; default: the selected one."""
        return cls(*cls.setup(folder, profile))

    @staticmethod
    def setup(folder, profile: str | None = None) -> tuple[list[Path], Path, list[str], list[str]]:
        """What an instance's settings say: (folders, Data, plugins in order, the game's archives)."""
        folder, said = Path(folder), {}
        if not (folder / "ModOrganizer.ini").exists():
            raise FileNotFoundError(f"{folder} is not a Mod Organizer instance: it has no ModOrganizer.ini")
        for line in _lines(folder / "ModOrganizer.ini"):
            name, eq, value = line.partition("=")
            if eq:
                said.setdefault(name, ini_value(value))
        base = said.get("base_directory", str(folder))

        def sub(key, default):
            return Path(said.get(key, f"{base}/{default}").replace("%BASE_DIR%", base))

        profiles = sub("profiles_directory", "profiles")
        chosen = profiles / (profile or said.get("selected_profile", "Default"))
        if not chosen.is_dir():
            known = ", ".join(p.name for p in profiles.iterdir()) if profiles.is_dir() else "none"
            raise FileNotFoundError(f"no profile {chosen.name}; there are: {known}")
        mods, data = sub("mod_directory", "mods"), Path(said["gamePath"]) / "Data"
        on = [mods / line[1:] for line in _lines(chosen / "modlist.txt") if line[0] == "+" and (mods / line[1:]).is_dir()]
        enabled = {n.lstrip("*").lower(): n[0] == "*" for n in _lines(chosen / "plugins.txt") if n[0] != "#"}
        order = [n for n in _lines(chosen / "loadorder.txt") if n[0] != "#" and enabled.get(n.lower(), True)]
        return [sub("overwrite_directory", "overwrite"), *on], data, order, _base_archives(data.parent, chosen)

    @classmethod
    def folders(cls, folders, data) -> Files:
        """Mod folders that are not installed, over the game's own Data; the first folder wins."""
        if not (Path(data) / "Skyrim.esm").exists():
            raise FileNotFoundError(f"{data} is not the game's Data folder: it has no Skyrim.esm")
        return cls(folders, data, unbuilt=True)

    def path(self, name) -> Path | None:
        """The loose file that wins."""
        got = self.loose.get(norm(name))
        return self.layers[got[0]] / got[1] if got else None

    def where(self, name) -> Path | None:
        """Who provides a file: a folder or an archive."""
        name = norm(name)
        if name in self.loose:
            return self.layers[self.loose[name][0]]
        return self.archives[self.packed[name]].path if name in self.packed else None

    def source(self, name) -> tuple | None:
        """Which file or archive a file comes from, with its stamp: the same as long as the file is."""
        where = self.path(name) or self.where(name)
        return (str(where), *(stamp(where) or ())) if where else None

    def has(self, name) -> bool:
        name = norm(name)
        return name in self.loose or name in self.packed

    def read(self, name) -> bytes | None:
        if path := self.path(name):
            return path.read_bytes()
        name = norm(name)
        if name in self.packed:
            return self.archives[self.packed[name]].read(name)
        if name.split("/", 1)[0] in KINDS:
            return None
        found = next((path for layer in self.layers if (path := inside(layer, name))), None)      # not listed: physics settings below SKSE
        return found.read_bytes() if found else None


def _vr_order(plugins):
    """Skyrim VR loads the DLC masters oldest file first, whatever loadorder.txt says."""
    at = [i for i, p in enumerate(plugins) if p.name.lower() in DLC]
    out = list(plugins)
    dlc = sorted((plugins[i] for i in at), key=lambda p: (p.stat().st_mtime_ns, DLC.index(p.name.lower())))
    for i, p in zip(at, dlc):
        out[i] = p
    return out


def _base_archives(root, profile):
    """The archives the ini files name; the profile's settings win over the game's own."""
    said = {}
    for path in (root / "Skyrim.ini", *(profile / f for f in ("skyrim.ini", "skyrimvr.ini", "skyrimcustom.ini"))):
        for line in _lines(path):
            name, _, value = line.partition("=")
            if name.strip().lower() in ("sresourcearchivelist", "sresourcearchivelist2"):
                said[name.strip().lower()] = value
    return [n.strip() for key in sorted(said) for n in said[key].split(",") if n.strip()]
