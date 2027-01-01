"""Pictures and measurements of looks, drawn on the graphics card without the game.

    renderer = Renderer(files)                             files: read(path below Data) -> bytes or None
    renderer.picture(look, 1024, 768)                      a PIL picture in memory: from the front and from behind
    renderer.measure(look)                                 Measurement
    for r in renderer.many(looks): r.look, r.picture, r.measurement, r.error       the fast way: files are read ahead

A look without anything to see raises NothingToDraw; its message is the reason. All calls from one thread.
`picture.info["lost"]` lists textures that were not found, `["missing"]` why meshes are missing, `["files"]` all it was made from."""
from __future__ import annotations

import ctypes
import math
import os
import re
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import moderngl
import numpy as np
from OpenGL import GL
from OpenGL.raw.GL.VERSION.GL_1_3 import glCompressedTexImage2D  # the wrapped one cannot take bytes
from PIL import Image

from . import dds, shaders
from .color import dominant
from .cover import LOOSE, Cover, fit
from .measure import measurement
from .mesh import BODIES, SKELETONS, TORSO, Dressed, Fitting, NothingToDraw, Piece, bit, region_of, texture_path
from .model import REGIONS, Look, Measurement

VIEWS = ("front", "back")
SUPER = 2                                 # points per side of a picture's point, each with SAMPLES of its own
SAMPLES = 4
FIELD = math.radians(18)                  # a long lens: hardly any distortion
MANNEQUIN = (0.36, 0.36, 0.36)            # light of the body: a matte, neutral grey stand
BACKGROUND = (0.42, 0.43, 0.45)
DARK = (0.03, 0.03, 0.035)                # behind pieces of pure light
PIECE = 100                               # stands for the piece where the measurement has numbers of regions
FLAT_SIZE = (456, 864)                    # the measurement: points per view
FLAT_FRAME = (36.0, 66.0, 68.0)           # half width, middle height, half height, in the game's units
HANDS_ONLY = [i for i, region in enumerate(REGIONS) if region not in ("upper_arm", "forearm", "hand")]
# Bodies differ in shape but share the layout of their skin texture: per sex the middle and radii of both nipples, genitals, both cheeks.
SKIN_SPOTS = [[(0.5645, 0.692, 0.011, 0.0085), (0.4355, 0.692, 0.011, 0.0085), (0.5, 0.94, 0.03, 0.045),
               (0.536, 0.12, 0.03, 0.031), (0.464, 0.12, 0.03, 0.031)],
              [(0.5755, 0.7025, 0.011, 0.0085), (0.4245, 0.7025, 0.011, 0.0085), (0.5, 0.972, 0.016, 0.03),
               (0.537, 0.117, 0.03, 0.031), (0.463, 0.117, 0.03, 0.031)]]
GENITALS = re.compile(r"vagina|pussy|labia|clit|genital|penis|schlong|scrotum")       # shapes of their own
FORMATS = {"rgba": GL.GL_RGBA, "bgra": GL.GL_BGRA, "rgb": GL.GL_RGB, "bgr": GL.GL_BGR, "rg": GL.GL_RG, "r": GL.GL_RED, "565": GL.GL_RGB}
CORNER = "3f 3f 2f 4f 1f"

# bits of the shader's settings in a mesh
SPECULAR, VERTEX_ALPHA, PALETTE, PALETTE_ALPHA, FALLOFF, ENVIRONMENT, MODEL_NORMALS, OWN_EMIT = (1 << n for n in (0, 3, 4, 5, 6, 7, 12, 22))
DECAL = 3 << 26
DEPTH_WRITE, TWO_SIDED, VERTEX_COLORS, GLOW_MAP = (1 << n for n in (0, 4, 5, 6))
# and of the program that draws them (shaders.py)
F = {name: 1 << n for n, name in enumerate(("mannequin", "model", "glow", "specular", "env", "mask", "hair", "effect", "palette",
                                            "palette_a", "falloff", "add", "pbr", "own", "shine", "cube", "solid"))}


@dataclass
class Result:
    look: Look
    picture: Image.Image | None = None
    measurement: Measurement | None = None
    error: str = ""


# --- textures

class Textures:
    """Textures on the card, packed as in their files; the ones not used for longest go when there are too many."""

    def __init__(self, files, limit: int, largest: int, unknown=frozenset()):
        """`unknown`: the packed formats this card cannot read."""
        self.files, self.limit, self.largest, self.unknown = files, limit, largest, unknown
        self.known: OrderedDict[str, tuple[int, int, bool]] = OrderedDict()       # path: (number, bytes, cube)
        self.size = 0
        one = lambda *color, cube=False: self._upload(dds.Picture(1, 1, "rgba", [[bytes(color)]] * (6 if cube else 1), cube))
        self.white, self.black, self.flat, self.grey = one(255, 255, 255, 255), one(0, 0, 0, 0), one(128, 128, 255, 90), one(128, 128, 128, 255)
        self.no_cube = one(90, 90, 90, 255, cube=True)

    def load(self, path: str) -> dds.Picture | None:
        """Reads a texture; may run on any thread."""
        try:
            data = self.files.read(path)
            picture = dds.read(data, self.largest) if data else None
            return dds.unpacked(picture) if picture and picture.format in self.unknown else picture
        except Exception:                     # a damaged file counts as a missing one
            return None

    def get(self, path: str, other: int, ready: dict, lost: list, cube: bool = False) -> int:
        path = texture_path(path)
        if not path:
            return other
        if path not in self.known:
            picture = ready[path] if path in ready else self.load(path)
            if picture is None:
                lost.append(path)
                return other
            self.known[path] = self._upload(picture), picture.size, picture.cube
            self.size += picture.size
        self.known.move_to_end(path)
        number, _, is_cube = self.known[path]
        return number if is_cube == cube else other

    def trim(self):
        while self.size > self.limit and self.known:
            _, (number, size, _) = self.known.popitem(last=False)
            GL.glDeleteTextures(1, [number])
            self.size -= size

    @staticmethod
    def _upload(p: dds.Picture) -> int:
        number = int(GL.glGenTextures(1))
        kind = GL.GL_TEXTURE_CUBE_MAP if p.cube else GL.GL_TEXTURE_2D
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(kind, number)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        for i, face in enumerate(p.faces):
            to = GL.GL_TEXTURE_CUBE_MAP_POSITIVE_X + i if p.cube else kind
            for level, data in enumerate(face):
                w, h = max(1, p.width >> level), max(1, p.height >> level)
                if isinstance(p.format, int):
                    glCompressedTexImage2D(to, level, p.format, w, h, 0, len(data), ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p))
                else:
                    number_type = GL.GL_UNSIGNED_SHORT_5_6_5 if p.format == "565" else GL.GL_UNSIGNED_BYTE
                    GL.glTexImage2D(to, level, GL.GL_RGBA8, w, h, 0, FORMATS[p.format], number_type, data)
        levels = min(len(face) for face in p.faces)
        if levels == 1 and max(p.width, p.height) > 1 and not isinstance(p.format, int):
            GL.glGenerateMipmap(kind)
        else:
            GL.glTexParameteri(kind, GL.GL_TEXTURE_MAX_LEVEL, levels - 1)
        GL.glTexParameteri(kind, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
        GL.glTexParameteri(kind, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameterf(kind, 0x84FE, 8.0)                 # sharp on slanted surfaces
        if p.format in ("r", dds.BC4, dds.BC4S):
            GL.glTexParameteriv(kind, GL.GL_TEXTURE_SWIZZLE_RGBA, [GL.GL_RED, GL.GL_RED, GL.GL_RED, GL.GL_ONE])
        elif not p.has_alpha:
            GL.glTexParameteri(kind, GL.GL_TEXTURE_SWIZZLE_A, GL.GL_ONE)
        return number


# --- cameras

@dataclass
class Camera:
    eye: np.ndarray
    axes: np.ndarray              # rows: right, up, towards the eye
    matrix: np.ndarray


def axes_of(yaw: float, pitch: float) -> np.ndarray:
    """yaw 0 looks the body in the face, 90 stands at its right hand; pitch: from above. In degrees."""
    a, b = math.radians(yaw), math.radians(pitch)
    back = np.array([math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)])
    right = np.cross([0, 0, 1.0], back)
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(back, right), back])


def camera(points: np.ndarray, yaw: float, pitch: float, aspect: float, least: float) -> Camera:
    """Fits the points into the picture; `least`: half the height it shows at the very least."""
    axes = axes_of(yaw, pitch)
    seen = points @ axes.T
    low, high = seen.min(0), seen.max(0)
    middle, half = (low + high) / 2, (high - low) / 2
    tall = max(half[1], half[0] / aspect, least) * 1.08
    slope = math.tan(FIELD / 2)
    away = tall / slope + half[2]
    eye = (middle + [0, 0, away]) @ axes
    near, far = max(away - half[2] - 150, away * 0.05), away + half[2] + 200
    look = np.eye(4)
    look[:3, :3], look[:3, 3] = axes, -axes @ eye
    lens = np.array([[1 / slope / aspect, 0, 0, 0], [0, 1 / slope, 0, 0], [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)], [0, 0, -1, 0]])
    return Camera(eye, axes, lens @ look)


def flat_camera(back: bool) -> np.ndarray:
    half, middle, tall = FLAT_FRAME
    side = -1 if back else 1          # from the front the body's right hand is on the left of the picture
    return np.array([[-side / half, 0, 0, 0], [0, 0, 1 / tall, -middle / tall], [0, -side / 200, 0, 0], [0, 0, 0, 1]])


def aim(dressed: Dressed):
    """(points to show, {view: (yaw, pitch)}, least half height, regions of the mannequin to leave out)."""
    pieces = [p for p in dressed.pieces if not p.stand and p.material.kind != "BSEffectShaderProperty"]
    pieces = pieces or [p for p in dressed.pieces if not p.stand] or dressed.pieces
    points = np.concatenate([p.verts[np.unique(p.tris)] for p in pieces])
    if dressed.look.figure:
        return np.concatenate([points, [[-10, 0, 0], [10, 0, 131]]]), {"front": (25, 5), "back": (205, 5), "side": (90, 5)}, 20, ()
    slots = dressed.look.claimed
    has = lambda *numbers: any(slots & bit(n) for n in numbers)
    if dressed.alone:
        return points, {"front": (25, 5), "back": (205, 5), "side": (90, 5)}, 5, ()
    if has(32):
        return np.concatenate([points, [[-10, 0, 58], [10, 0, 112]]]), {"front": (30, 6), "back": (205, 6), "side": (90, 6)}, 20, ()
    apart = np.abs(points[:, 0]).min() > 14                      # on the arms only, whatever slot it says: nails, claws
    hands = (has(33, 34, 36) or apart) and not has(30, 31, 37, 42)
    if hands or has(43) and not has(30, 31, 42, 44):
        right, left = points[points[:, 0] > 0], points[points[:, 0] <= 0]
        if np.abs(points[:, 0]).min() > (6 if hands else 2) or not len(right) or not len(left):      # nothing joins the two: one is enough
            points, turn = (right, 1) if len(right) else (left, -1)
            angles = {"front": (turn * 50, 15), "back": (turn * 150, 10), "side": (turn * 90, 10)}
            return points, angles, 6 if hands else 6.5, HANDS_ONLY if hands else ()
    if has(37, 38):
        return points, {"front": (35, 14), "back": (205, 10), "side": (90, 8)}, 9, ()
    if has(30, 31, 41, 42, 44) and points[:, 2].max() > 112:       # with the whole head, however small the piece
        points = np.concatenate([points, [[-7, -7, 114], [7, 10, 131]]])
    return points, {"front": (30, 6), "back": (205, 8), "side": (90, 6)}, 9 if has(35, 45) else 14, ()


def aim_posed(dressed: Dressed):
    """As `aim`, for somebody in a pose: the whole figure, however it lies or reaches."""
    solid = [p for p in dressed.body + dressed.pieces if p.material.kind != "BSEffectShaderProperty"]
    points = np.concatenate([p.verts[np.unique(p.tris)] for p in solid])
    return points, {"front": (20, 8), "back": (200, 8), "side": (90, 8)}, 20, ()


def on_heels(dressed: Dressed) -> bool:
    """Stockings made for high heels: they reach below the sole, and the flat foot would come through."""
    foot = REGIONS.index("foot")
    low = [p for p in dressed.pieces if not p.stand and p.verts[:, 2].min() < -2.5]
    return any(region_of(bone) == foot for p in low for bone in p.raw.bones)


def without_regions(piece: Piece, regions) -> Piece | None:
    keep = ~np.isin(piece.regions[piece.tris], regions).any(1)
    return replace(piece, tris=piece.tris[keep]) if keep.any() else None


# --- the card

@dataclass
class Draw:
    """One call: a stretch of the triangles and how they are covered."""
    piece: Piece
    first: int
    count: int
    middle: np.ndarray
    order: list[int] = field(default_factory=list)      # per view the start of its triangles, sorted from far to near


def unknown_formats(context) -> frozenset:
    """Packed textures a card with plain OpenGL 3.3 may not be able to read."""
    known, out = context.extensions, set()
    if "GL_EXT_texture_compression_s3tc" not in known:
        out |= {dds.DXT1, dds.DXT3, dds.DXT5}
    if context.version_code < 420 and "GL_ARB_texture_compression_bptc" not in known:
        out |= {dds.BC6H, dds.BC7}
    return frozenset(out)


class Renderer:
    def __init__(self, files, texture_mb: int = 512, largest_texture: int = 1024, workers: int = 6, context=None):
        self.fitting = Fitting(files)
        self.context = context or moderngl.create_standalone_context(require=330)
        self.card = self.context.info["GL_RENDERER"]
        self.textures = Textures(files, texture_mb << 20, largest_texture, unknown_formats(self.context))
        self.workers = max(1, min(workers, (os.cpu_count() or 2) // 2))
        program = self.context.program
        self.studio = program(shaders.STUDIO_VERTEX, shaders.STUDIO_FRAGMENT)
        self.flat = program(shaders.FLAT_VERTEX, shaders.FLAT_FRAGMENT)
        self.finish = program(shaders.FINISH_VERTEX, shaders.FINISH_FRAGMENT)
        for one in (self.studio, self.flat, self.finish):
            for name, unit in shaders.UNITS.items():
                if name in one:
                    one[name].value = unit
        self.finish_array = self.context.vertex_array(self.finish, [])
        self.shadow = self.context.depth_texture((1024, 1024))
        self.shadow.compare_func, self.shadow.repeat_x, self.shadow.repeat_y = "<=", False, False
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.shadow.glo)              # beyond its rim everything is lit
        for way in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, way, GL.GL_CLAMP_TO_BORDER)
        GL.glTexParameterfv(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_BORDER_COLOR, [1.0, 1.0, 1.0, 1.0])
        self.shadow_frame = self.context.framebuffer(depth_attachment=self.shadow)
        size = FLAT_SIZE[0] * 2, FLAT_SIZE[1]
        self.flat_frame = self.context.framebuffer([self.context.renderbuffer(size, 3)], self.context.depth_renderbuffer(size))
        self.targets, self.bare = {}, {}
        self.cover = Cover(self)
        self.back = 0.5                       # how far the mannequin steps back behind tight clothes

    # the public side

    def picture(self, look: Look, width: int = 1024, height: int = 768, views=VIEWS) -> Image.Image:
        """`views` stand side by side: "front", "back", "side" or (yaw, pitch) in degrees."""
        return self._picture(self.fitting.dress(look), {}, width, height, views)

    def measure(self, look: Look) -> Measurement:
        return self._measure(self.fitting.dress(look), {})

    def many(self, looks, width: int = 1024, height: int = 768, views=VIEWS, pictures: bool = True, measurements: bool = True):
        """A Result per look, in order. Reading and fitting run ahead on a few threads; nothing piles up."""
        looks, waiting = iter(looks), deque()
        with ThreadPoolExecutor(self.workers) as pool:
            def fill():
                while len(waiting) < self.workers * 2 and (look := next(looks, None)) is not None:
                    waiting.append((look, pool.submit(self.prepare, look, pictures)))
            fill()
            while waiting:
                look, job = waiting.popleft()
                fill()
                yield self.finished(look, job, width, height, views, pictures, measurements)

    def prepare(self, look: Look, picture: bool = True):
        """The part of the work that may run on any thread, for `finished`."""
        dressed = self.fitting.dress(look)
        if picture and any(p.rig for p in dressed.pieces):
            dressed.settled = self.fitting.pose(dressed).pieces
        paths = {texture_path(t) for p in dressed.pieces if not p.stand for t in p.material.textures}
        return dressed, {p: self.textures.load(p) for p in paths - {""} if p not in self.textures.known}

    def finished(self, look: Look, job, width: int, height: int, views=VIEWS, picture: bool = True, measurement: bool = True) -> Result:
        """`job`: the future of `prepare(look, picture)`."""
        out = Result(look)
        try:
            dressed, ready = job.result()
            if measurement:
                out.measurement = self._measure(dressed, ready)
            if picture:
                out.picture = self._picture(dressed, ready, width, height, views)
                if out.measurement:
                    out.measurement.colors = out.picture.info["colors"]
        except NothingToDraw as error:
            out.error = str(error)
        except (ValueError, IndexError, KeyError, moderngl.Error, GL.GLError) as error:       # one odd mesh does not stop the run
            out.error = f"{type(error).__name__}: {error}"
        return out

    # one look

    def _upload(self, dressed: Dressed, cameras: list[Camera]):
        """Everything of a look in one buffer. Returns (draws, a function that gives a program's vertex array, buffers)."""
        corners, triangles, draws, at, first = [], [], [], 0, 0
        for p in dressed.body + dressed.pieces:
            m, n = p.material, len(p.verts)
            row = np.empty((n, 13), "f4")
            row[:, :3], row[:, 3:6] = p.dummy if cameras and p.dummy else (p.verts, p.normals)
            row[:, 6:8] = p.uv * m.uv[2:] + m.uv[:2]
            row[:, 8:12] = 1
            if p.colors is not None:
                if m.flags2 & VERTEX_COLORS or m.type == 6:
                    row[:, 8:11] = p.colors[:, :3]
                if m.flags1 & VERTEX_ALPHA or m.kind == "BSEffectShaderProperty":
                    row[:, 11] = p.colors[:, 3]
            if p.skin and p.regions is not None:
                row[:, 12] = p.regions
            else:
                row[:, 12] = PIECE if p.loose is None else np.where(p.loose, LOOSE, PIECE)
            corners.append(row)
            tris = p.tris.astype("u4") + at
            triangles.append(tris)
            draw = Draw(p, first, tris.size, (p.verts.min(0) + p.verts.max(0)) / 2)
            first += tris.size
            if cameras and m.blend and not p.stand:
                centers = p.verts[p.tris].mean(1)
                for c in cameras:
                    triangles.append(tris[np.argsort(-np.linalg.norm(centers - c.eye, axis=1))])
                    draw.order.append(first)
                    first += tris.size
            draws.append(draw)
            at += n
        buffers = self.context.buffer(np.concatenate(corners).tobytes()), self.context.buffer(np.concatenate(triangles).tobytes())
        array = lambda program: self.context.vertex_array(program, [(buffers[0], CORNER, 0, 1, 2, 3, 4)], buffers[1], skip_errors=True)
        return draws, array, buffers

    def _hidden(self, dressed: Dressed, angles, points, least, ready) -> bool:
        """Whether the body covers nearly all of the piece from the front and from behind."""
        if dressed.look.claimed & bit(32) or np.ptp(points, 0).max() > 25:      # only small things vanish
            return False
        wide, tall = FLAT_SIZE
        cameras = [camera(points, *angles[v], wide / tall, least).matrix for v in VIEWS]
        count = lambda d: np.count_nonzero(self.numbers(d, ready, cameras, push=0.0)[..., 0] == PIECE)
        alone = count(replace(dressed, body=[]))
        return alone > 0 and count(dressed) < 0.15 * alone

    def _target(self, size):
        if size not in self.targets:
            self.shadow_frame.use()           # a frame must not be in use when it goes
            for parts in self.targets.values():
                for part in parts:
                    part.release()
            c, big = self.context, (size[0] * SUPER, size[1] * SUPER)
            light, depth = c.renderbuffer(big, 4, samples=SAMPLES, dtype="f2"), c.depth_renderbuffer(big, samples=SAMPLES)
            plain = c.texture(big, 4, dtype="f2")
            plain.repeat_x = plain.repeat_y = False
            self.targets = {size: (c.framebuffer([light], depth), light, depth, plain, c.framebuffer([plain]))}
        frame, _, _, plain, plain_frame = self.targets[size]
        return frame, plain, plain_frame

    def _picture(self, dressed: Dressed, ready: dict, width: int, height: int, views) -> Image.Image:
        c = self.context
        posed = dressed.look.pose and not dressed.alone
        points, angles, least, away = aim(dressed)
        if posed:
            away = ()
        if not away and on_heels(dressed):
            away = [REGIONS.index("foot")]
        if away:                              # the hip would stand behind the hand
            dressed = replace(dressed, body=[q for p in dressed.body if (q := without_regions(p, away))])
        if posed:
            dressed = self.fitting.pose(dressed)
            points, angles, least, _ = aim_posed(dressed)
        elif any(p.rig for p in dressed.pieces):
            dressed = self.fitting.pose(dressed)
            points, angles, least, _ = aim(dressed)
        edges = [round(i * width / len(views)) for i in range(len(views) + 1)]
        wide = max(b - a for a, b in zip(edges, edges[1:]))
        if dressed.body and not posed and self._hidden(dressed, angles, points, least, ready):       # worn inside: shown without the body
            dressed = replace(dressed, body=[])
        self.back = 1.0 if least >= 9 else 0.5                # a ring would show through a finger that steps back further
        glow = dressed.alone and all(p.material.kind == "BSEffectShaderProperty" for p in dressed.pieces)
        cameras = [camera(points, *(angles[v] if isinstance(v, str) else v), wide / height, least) for v in views]
        draws, array, buffers = self._upload(dressed, cameras)
        studio, flat = array(self.studio), array(self.flat)
        out, lost, colors = Image.new("RGB", (width, height)), [], []
        frame, plain, plain_frame = self._target((wide, height))
        done = c.simple_framebuffer((wide, height), 3)
        middle = (points.min(0) + points.max(0)) / 2
        try:
            for i, cam in enumerate(cameras):
                shade = self._shade(flat, draws, cam, points, least, ready, lost)
                frame.use()
                frame.clear(*(DARK if glow else BACKGROUND), 1.0, depth=1.0)
                self._studio_pass(studio, draws, cam, shade, i, ready, lost)
                c.copy_framebuffer(plain_frame, frame)
                done.use()
                c.disable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.CULL_FACE)
                self._bind(0, plain.glo)
                self.finish_array.render(moderngl.TRIANGLES, vertices=3)
                view = Image.frombytes("RGB", (wide, height), done.read(components=3, alignment=1))
                out.paste(view, (edges[i], 0))
                away = float((cam.eye - middle) @ cam.axes[2])
                done.clear(depth=1.0)
                self._flat_pass(flat, draws, cam.matrix, ready, lost, push=self.back * -(cam.matrix @ [*cam.eye, 1])[2] / away)
                piece = np.frombuffer(done.read(components=1, alignment=1), "u1").reshape(height, wide) == PIECE
                piece[1:-1, 1:-1] &= piece[:-2, 1:-1] & piece[2:, 1:-1] & piece[1:-1, :-2] & piece[1:-1, 2:]       # not its rim
                colors.append(np.asarray(view)[piece[::-1]])
        finally:
            self.shadow_frame.use()
            for thing in (studio, flat, done, *buffers):
                thing.release()
            self.textures.trim()
        meshes = {*SKELETONS, *(path for path, _ in BODIES[dressed.look.sex]), *(part.mesh for part in dressed.look.parts)}
        textures = {texture_path(t) for p in dressed.pieces if not p.stand for t in p.material.textures}
        out.info["files"] = sorted((meshes | textures | {p.rig.source for p in dressed.pieces if p.rig}) - {""})
        out.info["lost"], out.info["missing"], out.info["colors"] = sorted(set(lost)), dressed.lost, dominant(np.concatenate(colors))
        return out

    @staticmethod
    def _bind(unit: int, number: int, cube: bool = False):
        GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
        GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP if cube else GL.GL_TEXTURE_2D, number)

    def _shade(self, array, draws, cam: Camera, points, least: float, ready, lost) -> np.ndarray:
        """The depth picture of the key lamp, which stands upper left of the camera."""
        way = np.array([-0.55, 0.65, 0.75]) @ cam.axes
        way /= np.linalg.norm(way)
        right = np.cross([0, 0, 1.0], way)
        right /= np.linalg.norm(right)
        axes = np.stack([right, np.cross(way, right), way])
        middle = (points.min(0) + points.max(0)) / 2
        reach = max(np.linalg.norm(points.max(0) - points.min(0)) / 2 * 1.15, least * 2.2)
        matrix = np.eye(4)
        matrix[:3, :3] = axes / np.array([[reach], [reach], [-250]])
        matrix[:3, 3] = -matrix[:3, :3] @ middle
        self.shadow_frame.use()
        self.shadow_frame.clear(depth=1.0)
        self._flat_pass(array, draws, matrix, ready, lost)
        return matrix

    def _flat_pass(self, array, draws, matrix, ready, lost, push: float = 0.0, solid: float = 0.4):
        """Everything without light. Skin steps back by `push`; what lets more than `solid` through is a hole."""
        c, program = self.context, self.flat
        c.enable(moderngl.DEPTH_TEST)
        c.disable(moderngl.BLEND | moderngl.CULL_FACE)
        program["Camera"].write(matrix.T.astype("f4").tobytes())
        for draw in draws:
            p, m = draw.piece, draw.piece.material
            if m.kind == "BSEffectShaderProperty" or m.add:
                continue
            program["Push"].value = push if p.skin else 0.0
            program["Test"].value = 0.0 if p.skin else max(m.test, solid) if m.blend else m.test
            program["Alpha"].value = min(m.alpha, 1.0)
            if not p.skin:
                self._bind(0, self.textures.get(m.textures[0], self.textures.white, ready, lost))
                program["Skin"].value = 0
            else:
                has = lambda *regions: p.regions is not None and np.isin(p.regions, regions).any()
                program["Skin"].value = 5 if GENITALS.search(p.name.lower()) else -1 if has(*TORSO) else -2 if p.body and has(0) else 0
            array.render(moderngl.TRIANGLES, vertices=draw.count, first=draw.first)

    def _studio_pass(self, array, draws, cam: Camera, shade, view: int, ready, lost):
        c, program = self.context, self.studio
        program["Camera"].write(cam.matrix.T.astype("f4").tobytes())
        program["Shadow"].write(shade.T.astype("f4").tobytes())
        program["Eye"].value = tuple(cam.eye)
        program["View"].write(cam.axes.T.astype("f4").tobytes())
        self._bind(7, self.shadow.glo)
        see_through = [d for d in draws if d.order]
        decals = [d for d in draws if not d.order and d.piece.material.flags1 & DECAL and not d.piece.stand]
        solid = [d for d in draws if not d.order and d not in decals]
        see_through.sort(key=lambda d: -np.linalg.norm(d.middle - cam.eye))
        c.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        c.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        for draw in solid + decals + see_through:
            p, m = draw.piece, draw.piece.material
            decal = bool(m.flags1 & DECAL) and not p.stand
            GL.glDepthMask(not draw.order or bool(m.flags2 & DEPTH_WRITE) and m.kind != "BSEffectShaderProperty" and not m.add)
            c.depth_func = "<="
            (GL.glEnable if decal else GL.glDisable)(GL.GL_POLYGON_OFFSET_FILL)
            GL.glPolygonOffset(-1.0, -2.0)
            (c.disable if p.stand or m.flags2 & TWO_SIDED else c.enable)(moderngl.CULL_FACE)
            self._cover(program, p, ready, lost)
            array.render(moderngl.TRIANGLES, vertices=draw.count, first=draw.order[view] if draw.order else draw.first)
        GL.glDepthMask(True)
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)

    def _cover(self, program, p: Piece, ready, lost):
        """The shader's settings and textures for one shape."""
        m, x, t = p.material, self.textures, p.material.textures
        get = lambda i, other, cube=False: x.get(t[i], other, ready, lost, cube)
        program["Push"].value = self.back if p.body else 0.1 if p.stand else 0.0
        if p.stand:
            program["Flags"].value, program["Test"].value, program["Tint"].value = F["mannequin"], 0.0, MANNEQUIN
            for unit in (0, 1, 2, 3, 5, 6):
                self._bind(unit, x.white)
            return
        effect, pbr = m.kind == "BSEffectShaderProperty", "/pbr/" in texture_path(t[0])
        glow = bool(m.flags2 & GLOW_MAP) and bool(t[2]) and not effect
        env = bool(m.flags1 & ENVIRONMENT) and m.type == 1 and not effect and not pbr
        cube = get(4, x.no_cube, True) if env else x.no_cube
        mask = get(5, x.white if env else x.grey) if env or pbr else x.white
        on = dict(model=m.flags1 & MODEL_NORMALS and not effect, glow=glow, specular=m.flags1 & SPECULAR, env=env, mask=env and mask != x.white,
                  hair=m.type == 6 and not effect, effect=effect, palette=effect and m.flags1 & PALETTE and t[3],
                  palette_a=effect and m.flags1 & PALETTE_ALPHA and t[3], falloff=effect and m.flags1 & FALLOFF, add=m.add,
                  pbr=pbr and t[5], own=m.flags1 & OWN_EMIT and not effect and not pbr,
                  shine=t[7] and m.flags1 & MODEL_NORMALS, cube=cube != x.no_cube, solid=not m.blend)
        program["Flags"].value = sum(F[name] for name, yes in on.items() if yes)
        # all of them first: an upload uses the first unit itself
        units = (get(0, x.grey), get(1, x.flat) if not effect else x.flat, get(2, x.black) if glow else x.black,
                 get(3, x.white) if on["palette"] or on["palette_a"] else x.white, cube, mask, get(7, x.black) if on["shine"] else x.black)
        for unit, number in enumerate(units):
            self._bind(unit, number, cube=unit == 4)
        program["Turn"].write(p.turn.T.astype("f4").tobytes())
        program["Test"].value, program["Alpha"].value = m.test, m.alpha
        program["Specular"].value = *m.specular, m.strength
        program["Gloss"].value, program["Mirror"].value = m.gloss, m.environment
        program["Emit"].value, program["Tint"].value = tuple(m.emit), tuple(m.tint)
        program["Falloff"].value, program["Power"].value = tuple(m.falloff), m.power

    def numbers(self, dressed: Dressed, ready: dict, cameras=None, push: float = 0.5 / 200, solid: float = 0.5) -> np.ndarray:
        """What is seen where, in FLAT_SIZE and side by side: region (or PIECE), spot, upper half. Two cameras at most; default: front and back."""
        cameras = cameras or [flat_camera(False), flat_camera(True)]
        draws, array, buffers = self._upload(dressed, [])
        flat, (wide, tall) = array(self.flat), FLAT_SIZE
        self.flat["Spots"].value = SKIN_SPOTS[dressed.look.sex]
        self.flat_frame.use()
        self.flat_frame.clear(1.0, depth=1.0)
        try:
            for i, matrix in enumerate(cameras):
                self.flat_frame.viewport = i * wide, 0, wide, tall
                self._flat_pass(flat, draws, matrix, ready, [], push, solid)
        finally:
            self.flat_frame.viewport = 0, 0, wide * 2, tall
            for thing in (flat, *buffers):
                thing.release()
        return np.frombuffer(self.flat_frame.read(components=3, alignment=1), "u1").reshape(tall, wide * 2, 3)

    @staticmethod
    def _counted(numbers: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points per region (and PIECE), per spot, and by view, half and region."""
        seen, (wide, tall) = numbers.reshape(-1, 3).astype("i4"), FLAT_SIZE
        view = np.tile(np.arange(wide * 2) >= wide, tall)
        skin = seen[:, 0] < 16
        parts = np.bincount((view * 32 + (seen[:, 2] > 127) * 16 + seen[:, 0])[skin], minlength=64).reshape(2, 2, 16)
        return np.bincount(seen[:, 0], minlength=256), np.bincount(seen[:, 1], minlength=256)[1:9], parts

    def _regions(self, dressed: Dressed, ready: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Seen points per region, spot and part, from the front and from behind."""
        regions, spots, parts = self._counted(self.numbers(dressed, ready))
        return regions[:len(REGIONS)], spots, parts

    def _measure(self, dressed: Dressed, ready: dict) -> Measurement:
        sex = dressed.look.sex
        if sex not in self.bare:
            self.bare[sex] = self._regions(Dressed(dressed.look, [], self.fitting.mannequin(sex), False), {})
        seen = self.bare[sex] if dressed.alone else self._regions(dressed, ready)
        out = measurement(dressed, *(some for pair in zip(self.bare[sex], seen) for some in pair))
        out.cover, out.fit = self.cover.measure(dressed, ready), fit(dressed, self.fitting.mannequin(sex))
        return out
