"""Requests as JSON, and the loop that answers them one line each over stdin and stdout.

    {"id": 7, "armor": "Skyrim.esm|0x12E46", "sex": "female", "out": "D:/pictures/7.png", "measure": true}
    {"id": 7, "ok": true, "out": "D:/pictures/7.png", "lost": [], "missing": [], "files": [...], "measurement": {...}}

Answers come in the order of the requests. Send several ahead: files are read for the next ones while one is drawn."""
from __future__ import annotations

import base64
import json
import math
import os
import sys
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread

from PIL import Image

from . import __version__
from .draw import VIEWS, Renderer, Result
from .files import norm
from .mesh import bit, own_slots
from .model import FEMALE, MEASURING, SEXES, Look, Measurement, Part, Swap
from .pose import PoseError, find
from .records import Armory

PROTOCOL = 1
LARGEST = 4096                 # points per side
KNOWN = {"id", "armor", "mesh", "parts", "slots", "sex", "pose", "tint", "figure", "out", "png", "width", "height", "views", "measure"}
WRONG = (ValueError, TypeError, KeyError, OSError)          # what a request can be at fault for; NothingToDraw, PoseError, RecordError are ValueErrors


class AskError(ValueError):
    """The request makes no sense; the message says why."""


@dataclass
class Request:
    look: Look
    out: Path | None
    png: bool                  # the picture in the answer
    width: int
    height: int
    views: tuple
    measure: bool

    @property
    def picture(self) -> bool:
        return bool(self.out or self.png)


def _list(value) -> list:
    return [] if value is None else value if isinstance(value, list) else [value]


def _size(ask: dict, name: str, usual: int) -> int:
    value = ask.get(name, usual)
    if type(value) is not int or not 16 <= value <= LARGEST:
        raise AskError(f"{name}: a whole number from 16 to {LARGEST}")
    return value


def _slots(value) -> int:
    if not all(type(slot) is int and 30 <= slot < 62 for slot in _list(value)):
        raise AskError("slots: numbers from 30 to 61")
    return sum(bit(slot) for slot in set(_list(value)))


def _view(value):
    if value in ("front", "back", "side"):
        return value
    if isinstance(value, list) and len(value) == 2 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in value) and abs(value[1]) < 90:
        return tuple(value)
    raise AskError('views: "front", "back", "side" or [degrees around, degrees from above]')


class Studio:
    """Understands requests and answers them."""

    def __init__(self, files, threads: int = 6):
        self.files, self.renderer = files, Renderer(files, workers=threads)

    @cached_property
    def armory(self) -> Armory:
        return Armory(self.files)

    def part(self, ask: dict) -> Part:
        mesh = norm(ask["mesh"]) if isinstance(ask.get("mesh"), str) else ""
        if not mesh.endswith(".nif"):
            raise AskError("mesh: the path of a .nif below Data")
        mesh = mesh.removeprefix("data/")
        mesh = mesh if mesh.startswith("meshes/") else f"meshes/{mesh}"
        slots = _slots(ask["slots"]) if ask.get("slots") else own_slots(self.renderer.fitting.nif(mesh))
        swaps = [Swap(str(s["shape"]), int(s.get("index", -1)), tuple(s["textures"])) for s in _list(ask.get("swaps"))]
        return Part(mesh, slots, tuple(swaps))

    def request(self, ask: dict) -> Request:
        if not isinstance(ask, dict):
            raise AskError("a request is a JSON object")
        if unknown := ask.keys() - KNOWN:
            raise AskError(f"unknown: {', '.join(sorted(unknown))}")
        if ask.get("sex") not in (None, *SEXES):
            raise AskError('sex: "female" or "male"')
        sex = SEXES.index(ask["sex"]) if ask.get("sex") else None
        looks = []
        for armor in _list(ask.get("armor")):             # all on the body the first one is for
            looks.append(self.armory.look(str(armor), sex if sex is not None or not looks else looks[0].sex))
        parts = [part for look in looks for part in look.parts]
        parts += [self.part({"mesh": mesh, "slots": ask.get("slots")}) for mesh in _list(ask.get("mesh"))]
        parts += [self.part(part) for part in _list(ask.get("parts"))]
        if not parts:
            raise AskError("nothing to draw: give armor, mesh or parts")
        slots = _slots(ask.get("slots"))
        for look in looks:
            slots |= look.slots
        tint = ask.get("tint")
        if tint is not None and not (isinstance(tint, list) and len(tint) == 3 and all(isinstance(t, (int, float)) and 0 <= t <= 1 for t in tint)):
            raise AskError("tint: red, green and blue from 0 to 1")
        look = Look(tuple(dict.fromkeys(parts)), looks[0].sex if looks else FEMALE if sex is None else sex, slots, self.pose(ask.get("pose")),
                    tuple(tint) if tint else None, bool(ask.get("figure")))
        views = tuple(map(_view, _list(ask.get("views")))) or VIEWS
        out = Path(ask["out"]) if ask.get("out") else None
        if out and (not out.is_absolute() or out.suffix.lower() not in (".png", ".jpg", ".webp")):
            raise AskError("out: a full path ending in .png, .jpg or .webp")
        if out and not out.parent.is_dir():
            raise AskError(f"out: there is no folder {out.parent}")
        return Request(look, out, bool(ask.get("png")), _size(ask, "width", 1024), _size(ask, "height", 768), views, bool(ask.get("measure")))

    def pose(self, asked: str | None):
        """A file on disk, or one of the load order."""
        if not asked:
            return None
        path, _, at = asked.partition(".hkx")
        inside = self.files.path(f"{path}.hkx") if not Path(f"{path}.hkx").is_file() else None
        found = find(f"{inside}{at}" if inside else asked)
        if len(found) > 1:
            raise PoseError(f"{asked} is a folder: give one file")
        return found[0]

    def answer(self, request: Request, job) -> dict:
        done = self.renderer.finished(request.look, job, request.width, request.height, request.views, request.picture, request.measure)
        if done.error:
            return {"ok": False, "error": done.error}
        return {"ok": True, "sex": SEXES[request.look.sex], "look": request.look.key} | self._told(request, done)

    def once(self, ask: dict) -> dict:
        """The answer to one request; raises what is wrong with it."""
        request, job = self.request(ask), Future()
        job.set_result(self.renderer.prepare(request.look, request.picture))
        answer = self.answer(request, job)
        if not answer["ok"]:
            raise AskError(answer["error"])
        return answer

    @staticmethod
    def _told(request: Request, done: Result) -> dict:
        out = {}
        if done.picture:
            out |= {name: done.picture.info[name] for name in ("lost", "missing", "files")}
            if request.out:
                save(done.picture, request.out)
                out["out"] = str(request.out)
            if request.png:
                packed = BytesIO()
                done.picture.save(packed, "png", compress_level=1, pnginfo=None)
                out["png"] = base64.b64encode(packed.getvalue()).decode()
        if done.measurement:
            out["measurement"] = plain(done.measurement)
        return out


def save(picture: Image.Image, path: Path) -> None:
    """All of it or nothing: somebody may be waiting for the file."""
    part = path.with_name(f"{path.stem}.{os.getpid()}.part{path.suffix}")
    try:
        picture.save(part, quality=92) if path.suffix.lower() != ".png" else picture.save(part)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def plain(measurement: Measurement) -> dict:
    """For JSON. The hashes as text: many readers round such large numbers."""
    out = asdict(measurement)
    return out | {name: f"{out[name]:016x}" for name in ("geometry", "topology", "texture")}


def serve(studio: Studio, lines, write) -> None:
    """`lines`: the requests; `write(dict)`: takes an answer. Returns when the lines end and all are answered."""
    inbox, waiting, most, open_ = SimpleQueue(), deque(), studio.renderer.workers * 2, True

    def listen():
        for line in lines:
            if line.strip():
                inbox.put(line)
        inbox.put(None)

    def begin(line: str, pool) -> None:
        number = None
        try:
            ask = json.loads(line)
            number = ask.get("id") if isinstance(ask, dict) else None
            request = studio.request(ask)
            waiting.append((number, request, pool.submit(studio.renderer.prepare, request.look, request.picture)))
        except WRONG as error:
            waiting.append((number, None, explained(error)))

    Thread(target=listen, daemon=True).start()
    write({"ready": True, "protocol": PROTOCOL, "version": __version__, "measuring": MEASURING, "card": studio.renderer.card})
    with ThreadPoolExecutor(studio.renderer.workers) as pool:
        while open_ or waiting:
            while open_ and len(waiting) < most:
                try:
                    line = inbox.get(block=not waiting)
                except Empty:
                    break
                if line is None:
                    open_ = False
                else:
                    begin(line, pool)
            if not waiting:
                continue
            number, request, job = waiting.popleft()
            try:
                answer = studio.answer(request, job) if request else {"ok": False, "error": job}
            except WRONG as error:
                answer = {"ok": False, "error": explained(error)}
            write({"id": number} | answer)


def explained(error: Exception) -> str:
    if isinstance(error, json.JSONDecodeError):
        return f"not JSON: {error}"
    if isinstance(error, KeyError):
        return f"missing: {error.args[0]}"
    if isinstance(error, OSError) and error.strerror:
        return f"{error.strerror}: {error.filename}" if error.filename else error.strerror
    return str(error) or type(error).__name__


def over_pipes(studio: Studio) -> None:
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    answers, sys.stdout = sys.stdout, sys.stderr               # a stray print must not get between the answers
    answers.reconfigure(encoding="utf-8", newline="\n")

    def write(answer: dict) -> None:
        answers.write(json.dumps(answer, ensure_ascii=False, separators=(",", ":")) + "\n")
        answers.flush()
    serve(studio, sys.stdin, write)

