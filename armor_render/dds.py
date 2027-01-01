"""Reads a .dds as the card takes it, without unpacking: read(bytes, largest side) -> Picture; `unpacked` for cards that do not know its format."""
from __future__ import annotations

import struct
from dataclasses import dataclass, replace

from PIL import Image

DXT1, DXT3, DXT5, BC4, BC4S, BC5, BC5S, BC6H, BC7 = 0x83F1, 0x83F2, 0x83F3, 0x8DBB, 0x8DBC, 0x8DBD, 0x8DBE, 0x8E8F, 0x8E8C
FOUR = {b"DXT1": (DXT1, 8), b"DXT2": (DXT3, 16), b"DXT3": (DXT3, 16), b"DXT4": (DXT5, 16), b"DXT5": (DXT5, 16),
        b"ATI1": (BC4, 8), b"BC4U": (BC4, 8), b"BC4S": (BC4S, 8), b"ATI2": (BC5, 16), b"BC5U": (BC5, 16), b"BC5S": (BC5S, 16)}
DX10 = {71: (DXT1, 8), 72: (DXT1, 8), 74: (DXT3, 16), 75: (DXT3, 16), 77: (DXT5, 16), 78: (DXT5, 16), 80: (BC4, 8), 81: (BC4S, 8),
        83: (BC5, 16), 84: (BC5S, 16), 95: (BC6H, 16), 98: (BC7, 16), 99: (BC7, 16), 28: ("rgba", 0), 29: ("rgba", 0),
        87: ("bgra", 0), 88: ("bgra", 0), 91: ("bgra", 0), 93: ("bgra", 0), 49: ("rg", 0), 61: ("r", 0)}
PILLOW = {DXT1: ("RGBA", 1, "DXT1"), DXT3: ("RGBA", 2, "DXT3"), DXT5: ("RGBA", 3, "DXT5"), BC4: ("L", 4, "BC4"), BC5: ("RGB", 5, "BC5"),
          BC5S: ("RGB", 5, "BC5S"), BC6H: ("RGB", 6, "BC6H"), BC7: ("RGBA", 7, "BC7")}
BYTES = {"rgba": 4, "bgra": 4, "bgr": 3, "rgb": 3, "565": 2, "rg": 2, "r": 1}


@dataclass
class Picture:
    width: int
    height: int
    format: int | str            # the card's number for a packed one, else the order of the colours
    faces: list[list[bytes]]     # per face its levels, the biggest first
    cube: bool = False
    has_alpha: bool = True

    @property
    def size(self) -> int:
        return sum(len(level) for face in self.faces for level in face)


def read(data: bytes, largest: int = 1 << 30) -> Picture:
    """Levels bigger than `largest` are left out where the file has smaller ones."""
    if data[:4] != b"DDS ":
        raise ValueError("not a dds")
    height, width = struct.unpack_from("<2I", data, 12)
    levels = max(1, struct.unpack_from("<I", data, 28)[0])
    flags, four, bits, red, _, _, alpha = struct.unpack_from("<I4s5I", data, 80)
    cube, at = bool(struct.unpack_from("<I", data, 112)[0] & 0x200), 128
    if flags & 4 and four == b"DX10":
        kind, _, misc, _ = struct.unpack_from("<4I", data, 128)
        found, cube, at = DX10.get(kind), cube or bool(misc & 4), 148
    elif flags & 4:
        found = FOUR.get(four)
    else:
        found = {32: ("rgba" if red == 0xFF else "bgra", 0), 24: ("rgb" if red == 0xFF else "bgr", 0), 8: ("r", 0),
                 16: ("565", 0) if red == 0xF800 else ("rg", 0) if red == 0xFF else None}.get(bits)
    if not found:
        raise ValueError(f"unknown dds format {four} {bits}")
    form, block = found
    skip = 0
    while max(width, height) >> skip > largest and skip + 1 < levels:
        skip += 1
    faces = []
    for _ in range(6 if cube else 1):
        face = []
        for level in range(levels):
            w, h = max(1, width >> level), max(1, height >> level)
            size = (w + 3) // 4 * ((h + 3) // 4) * block if block else w * h * BYTES[form]
            if at + size > len(data):
                break
            if level >= skip:
                face.append(data[at:at + size])
            at += size
        if not face:
            raise ValueError("dds ends too early")
        faces.append(face)
    has_alpha = form not in ("r", "rg", "rgb", "bgr", "565") and not (bits == 32 and not flags & 4 and not alpha)
    return Picture(max(1, width >> skip), max(1, height >> skip), form, faces, cube, has_alpha)


def unpacked(p: Picture) -> Picture:
    """A packed picture in plain bytes."""
    if p.format not in PILLOW:
        raise ValueError("this graphics card cannot read the texture's format")
    mode, *how = PILLOW[p.format]
    size = lambda level: (max(1, p.width >> level), max(1, p.height >> level))
    faces = [[Image.frombytes(mode, size(i), data, "bcn", *how).tobytes() for i, data in enumerate(face)] for face in p.faces]
    return replace(p, format={"RGBA": "rgba", "RGB": "rgb", "L": "r"}[mode], faces=faces)
