"""A small made-up game on disk: plugins, an archive, meshes."""
import struct
import zlib

from nifs import Nif, box, dds, world

HUMAN, NORD, CHILD_RACE, WOLF = 0x19, 0x13746, 0x2C65B, 0x500


def sub(name, data):
    data = data.encode() + b"\0" if isinstance(data, str) else data
    return name.encode() + struct.pack("<H", len(data)) + data


def form(number):
    return struct.pack("<I", number)


def record(kind, number, *subs, flags=0, packed=False):
    body = b"".join(subs)
    if packed:
        body, flags = struct.pack("<I", len(body)) + zlib.compress(body), flags | 0x40000
    return kind.encode() + struct.pack("<IIIII", len(body), flags, number, 0, 44) + body


def plugin(path, records, masters=(), flags=0):
    out = record("TES4", 0, sub("HEDR", bytes(12)), *(sub("MAST", m) + sub("DATA", bytes(8)) for m in masters), flags=flags)
    kinds = {}
    for r in records:
        kinds[r[:4]] = kinds.get(r[:4], b"") + r
    for kind, body in kinds.items():
        out += b"GRUP" + struct.pack("<I", 24 + len(body)) + kind + bytes(12) + body
    path.write_bytes(out)


def armor(number, editor_id, addons, slots=4, *more, **options):
    return record("ARMO", number, sub("EDID", editor_id), sub("FULL", editor_id), sub("BOD2", struct.pack("<II", slots, 2)),
                  *(sub("MODL", form(a)) for a in addons), *more, **options)


def addon(number, male="", female="", race=HUMAN, slots=4, weights=(0, 0), swaps=b"", **options):
    return record("ARMA", number, sub("BOD2", struct.pack("<II", slots, 2)), sub("RNAM", form(race)),
                  sub("DNAM", bytes([0, 0, 2 * weights[0], 2 * weights[1]]) + bytes(8)), sub("MOD2", male) if male else b"",
                  sub("MO2S", swaps) if swaps else b"", sub("MOD3", female) if female else b"", **options)


def race(number, name, skeleton="Actors\\Character\\Character Assets\\skeleton.nif", flags=0):
    return record("RACE", number, sub("EDID", name), sub("DATA", bytes(32) + form(flags) + bytes(92)), sub("ANAM", skeleton))


def texture_set(number, *paths):
    return record("TXST", number, *(sub(f"TX{i:02}", path) for i, path in enumerate(paths)))


def swap(shape, number):
    return struct.pack("<II", 1, len(shape)) + shape.encode() + struct.pack("<Ii", number, 0)


def bsa(path, files):
    """An archive of version 105, nothing packed."""
    folders = {}
    for name, data in files.items():
        folder, file = name.replace("/", "\\").rsplit("\\", 1)
        folders.setdefault(folder, {})[file] = data
    texts = b"".join(f.encode() + b"\0" for fs in folders.values() for f in fs)
    count, lengths = sum(map(len, folders.values())), sum(len(f) + 1 for f in folders)
    out = struct.pack("<4s8I", b"BSA\0", 105, 36, 3, len(folders), count, lengths, len(texts), 0)
    out += b"".join(struct.pack("<QIIQ", 0, len(fs), 0, 0) for fs in folders.values())
    at, blocks, content = len(out) + lengths + len(folders) + 16 * count + len(texts), b"", b""
    for folder, fs in folders.items():
        blocks += bytes([len(folder) + 1]) + folder.encode() + b"\0"
        for data in fs.values():
            blocks += struct.pack("<QII", 0, len(data), at + len(content))
            content += data
    path.write_bytes(out + blocks + texts + content)


def put(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def mesh(low=(-11, -6, 40), high=(11, 6, 121), texture="textures/red.dds", name="Shirt"):
    nif = Nif()
    return nif.bytes(nif.node("Root", [nif.shape(name, *box(low, high, 2), nif.material(texture))]))


def install(tmp_path):
    """Data of a game with its body in an archive and one armor."""
    data = tmp_path / "game/Data"
    data.mkdir(parents=True)
    bsa(data / "Skyrim - Meshes0.bsa", {**world(), "meshes/clothes/plain.nif": mesh()})
    plugin(data / "Skyrim.esm", [
        race(HUMAN, "DefaultRace"), race(NORD, "NordRace"), race(CHILD_RACE, "NordRaceChild", flags=4), race(WOLF, "WolfRace", "Actors\\Canine\\skeleton.nif"),
        armor(0x800, "ClothesPlain", [0x900]), addon(0x900, "clothes\\plain.nif")], flags=1)
    put(data, "textures/green.dds", dds(20, 200, 20, 255))
    return data
