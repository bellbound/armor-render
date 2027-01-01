"""Cloth and hair with SMP physics, settled as they hang in the game: `rig(nif, files, ...)` -> Rig or None, `settle(rig, ...)` -> how its
bones moved.

The bones, joints and limits come from the XML the mesh names. Each bone is a rigid body, moved in small steps until it rests
(position based dynamics). Only the body and the floor are in the way, not other clothes. Vectors lie in columns: 3 x bones, turns 4 x bones (w first)."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

GRAVITY = 687.0                   # 9.8 m/s² in the game's units
STEP, DAMPING = 1 / 240, 5.0
STAGES, STAGE_STEPS = 24, 10      # on the way into a pose, so that legs push a skirt instead of appearing in front of it
REST_STEPS, QUIET = 480, 0.004    # then at most this long, until nothing moves further than this in a step
TIGHTEN = 20
ARM = 4.0                         # sets a bone's inertia; where it comes to rest does not depend on it
SAMPLES, GAP = 10, 0.4            # corners per bone that feel the body, and how far they stay away from it
INSIDE, BESIDE = 2.5, 3.0         # deeper in the body from the start: made so. Further beside the nearest corner of the body: free


@dataclass
class Rig:
    source: str                   # the XML
    bones: list[str]              # the moving ones, then the ones that hold them
    places: np.ndarray            # where they stand before
    leads: list[str]              # of the holding ones: the bone of the skeleton each follows
    mass: np.ndarray
    fall: np.ndarray              # share of gravity
    joints: dict                  # a, b: numbers of bones; at_a, at_b, turn_a, turn_b: the joint seen from them; limits and springs
    batches: list[np.ndarray]     # joints that share no moving bone
    carried: dict[str, str]       # bones that hang on a moving one


# --- turns

def cross(a, b):
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[0], out[1], out[2] = a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]
    return out


def times(a, b):
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[0] = a[0] * b[0] - (a[1:] * b[1:]).sum(0)
    out[1:] = a[0] * b[1:] + b[0] * a[1:] + cross(a[1:], b[1:])
    return out


def back(q):
    return q * np.array([[1], [-1], [-1], [-1]])


def turned(q, v):
    t = 2 * cross(q[1:], v)
    return v + q[0] * t + cross(q[1:], t)


def nudged(q, by):
    """Turned further by a small angle."""
    out = q + 0.5 * times(np.concatenate([np.zeros((1, by.shape[1])), by]), q)
    return out / np.sqrt((out * out).sum(0))


def turns(matrices) -> np.ndarray:
    """Of n x 4 x 4 matrices, whatever their size."""
    m = np.asarray(matrices, "f8").reshape(-1, 4, 4)[:, :3, :3]
    m = m / np.cbrt(np.abs(np.linalg.det(m)))[:, None, None]
    x, y, z = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    a, b, c = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    d, e, f = m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1]
    ways = np.array([[1 + x + y + z, a, b, c], [a, 1 + x - y - z, d, e], [b, d, 1 - x + y - z, f], [c, e, f, 1 - x - y + z]])
    best = np.argmax([ways[i, i] for i in range(4)], 0)
    q = ways[best, :, np.arange(len(m))].T
    return q / np.sqrt((q * q).sum(0))


def matrices(q, x) -> np.ndarray:
    out = np.tile(np.eye(4), (q.shape[1], 1, 1))
    for i, axis in enumerate(np.eye(3)):
        out[:, :3, i] = turned(q, np.repeat(axis[:, None], q.shape[1], 1)).T
    out[:, :3, 3] = x.T
    return out


def between(a: np.ndarray, b: np.ndarray, share: float) -> np.ndarray:
    """n x 4 x 4 matrices part of the way from a to b."""
    p, q = turns(a), turns(b)
    q = np.where((p * q).sum(0) < 0, -q, q)
    mix = p + (q - p) * share
    out = matrices(mix / np.sqrt((mix * mix).sum(0)), (a[:, :3, 3] + (b[:, :3, 3] - a[:, :3, 3]) * share).T)
    size = lambda m: np.cbrt(np.abs(np.linalg.det(m[:, :3, :3])))
    out[:, :3, :3] *= (size(a) + (size(b) - size(a)) * share)[:, None, None]
    return out


# --- the XML

def below_data(link: str) -> str:
    """The path a mesh names, relative to Data."""
    return re.sub(r"/+", "/", link.replace("\\", "/")).strip("/ ").lower().removeprefix("data/")


def _vector(e, default=0.0) -> list[float]:
    return [float(e.get(k, default)) for k in "xyz"]


def _bone(e, out: dict) -> dict:
    out = dict(out)
    for c in e:
        if c.tag in ("mass", "gravity-factor") and c.text:
            out[c.tag] = float(c.text)
    return out


LIMITS = ("linearLowerLimit", "linearUpperLimit", "angularLowerLimit", "angularUpperLimit", "linearStiffness", "angularStiffness",
          "linearEquilibrium", "angularEquilibrium")


def _joint(e, out: dict) -> dict:
    out = dict(out)
    for c in e:
        if c.tag in LIMITS:
            out[c.tag] = _vector(c)
        elif c.tag in ("frameInA", "frameInB"):
            basis, origin = c.find("basis"), c.find("origin")
            q = [1.0, 0, 0, 0] if basis is None else [float(basis.get(k, 0)) for k in "wxyz"]
            out["frame"] = c.tag[-1], q if any(q) else [1.0, 0, 0, 0], [0.0] * 3 if origin is None else _vector(origin)
        elif c.tag == "frameInLerp":
            out["frame"] = "lerp", float(c.findtext("rotationLerp") or 0), float(c.findtext("translationLerp") or 0)
    return out


def described(data: bytes) -> tuple[dict[str, dict], list[tuple[str, str, dict]]]:
    """({bone: settings}, [(bone a, bone b, settings)]). Defaults hold for what stands below them."""
    root = ET.fromstring(data)
    for e in root.iter():
        if isinstance(e.tag, str):
            e.tag = e.tag.rsplit("}", 1)[-1]
    bones, joints = {}, []
    usual = {"": {"mass": 0.0, "gravity-factor": 1.0}}
    limits = {k: [1.0] * 3 if "Lower" in k else [-1.0] * 3 if "Upper" in k else [0.0] * 3 for k in LIMITS}
    held = {"": {"frame": ("B", [1.0, 0, 0, 0], [0.0] * 3)} | limits}

    def read(parent):
        for e in parent:
            if e.tag == "bone-default":
                usual[e.get("name", "")] = _bone(e, usual.get(e.get("extends", ""), usual[""]))
            elif e.tag == "generic-constraint-default":
                held[e.get("name", "")] = _joint(e, held.get(e.get("extends", ""), held[""]))
            elif e.tag == "bone":
                bones.setdefault(e.get("name", "").lower(), _bone(e, usual.get(e.get("template", ""), usual[""])))
            elif e.tag == "generic-constraint":
                joints.append((e.get("bodyA", "").lower(), e.get("bodyB", "").lower(), _joint(e, held.get(e.get("template", ""), held[""]))))
            elif e.tag == "constraint-group":
                read(e)

    read(root)
    return bones, joints


def rig(nif, files, skeleton, nodes: dict[str, np.ndarray], follow) -> Rig | None:
    """`nodes`: where the bones of the mesh stand; `follow(name)`: the bone of the skeleton one goes along with.
    None: nothing moves, or the XML is not there or damaged; then the game leaves it stiff too."""
    if not nif.link:
        return None
    try:
        source = below_data(nif.link)
        data = files.read(source)
        bones, joints = described(data) if data else ({}, [])
    except (ET.ParseError, ValueError, OSError):
        return None
    stands = lambda name: skeleton.get(name) if skeleton.get(name) is not None else nodes.get(name)
    joints = [j for j in joints if j[0] != j[1] and all(stands(n) is not None for n in j[:2])]
    moving = {n for n, b in bones.items() if b["mass"] > 0 and n in nodes and skeleton.get(n) is None}
    held, grown = {n for j in joints for n in j[:2]} - moving, True         # what nothing holds would fall for ever
    while grown:
        more = {n for j in joints for n in j[:2] if held & set(j[:2])} - held
        held, grown = held | more, bool(more)
    moving &= held
    joints = [j for j in joints if moving & set(j[:2])]
    if not joints:
        return None
    names = sorted(moving) + sorted({n for j in joints for n in j[:2]} - moving)
    number, count = {n: i for i, n in enumerate(names)}, len(moving)
    places = np.array([stands(n) for n in names])
    x, q = places[:, :3, 3].T, turns(places)
    a, b = (np.array([number[j[i]] for j in joints]) for i in (0, 1))
    at, turn = np.empty((3, len(joints))), np.empty((4, len(joints)))
    for i, (_, _, said) in enumerate(joints):
        kind, basis, origin = said["frame"]
        if kind == "lerp":
            at[:, i], turn[:, i] = x[:, a[i]] * (1 - origin) + x[:, b[i]] * origin, q[:, (a if basis < 0.5 else b)[i]]
        else:
            one = (a if kind == "A" else b)[i:i + 1]
            at[:, i:i + 1] = x[:, one] + turned(q[:, one], np.array(origin)[:, None])
            turn[:, i:i + 1] = times(q[:, one], np.array(basis)[:, None] / np.linalg.norm(basis))
    said = {k: np.array([j[2][k] for j in joints]).T for k in LIMITS}
    for kind in ("linear", "angular"):                                         # lower above upper: free
        low, high = said[f"{kind}LowerLimit"], said[f"{kind}UpperLimit"]
        said[f"{kind}LowerLimit"] = np.where(low > high, -np.inf, low)
        said[f"{kind}UpperLimit"] = np.where(low > high, np.inf, high)
    said |= dict(a=a, b=b, at_a=turned(back(q[:, a]), at - x[:, a]), at_b=turned(back(q[:, b]), at - x[:, b]),
                 turn_a=times(back(q[:, a]), turn), turn_b=times(back(q[:, b]), turn))
    batches: list[tuple[set, list]] = []
    for i, (one, other, _) in enumerate(joints):
        uses = {one, other} & moving
        free = next((batch for batch in batches if not batch[0] & uses), None)
        if free is None:
            batches.append(free := (set(), []))
        free[0].update(uses)
        free[1].append(i)
    mass = np.array([bones[n]["mass"] for n in names[:count]])
    above = {n.name.lower(): nif.nodes[n.parent].name.lower() for n in nif.nodes.values() if n.parent in nif.nodes}
    carried = {}
    for name in nodes:
        up, seen = above.get(name, ""), {name}
        while up and up not in moving and up not in seen and skeleton.get(up) is None:
            seen.add(up)
            up = above.get(up, "")
        if up in moving and name not in moving and skeleton.get(name) is None:
            carried[name] = up
    return Rig(source, names, places, [follow(n) for n in names[count:]], np.maximum(mass, mass.max() / 30),
               np.array([bones[n]["gravity-factor"] for n in names[:count]]), said, [np.array(rows) for _, rows in batches], carried)


# --- moving

class Skin:
    """The surface of the body in one moment."""

    def __init__(self, verts: np.ndarray, normals: np.ndarray):
        self.verts, self.normals, self.tree = verts, normals, cKDTree(verts)
        self.floor = min(0.0, float(verts[:, 2].min()))

    def near(self, points: np.ndarray) -> np.ndarray:
        return self.tree.query(points)[1]

    def height(self, points: np.ndarray, near: np.ndarray) -> np.ndarray:
        """How far above the body; far where it is not next to it."""
        way = points - self.verts[near]
        up = (way * self.normals[near]).sum(-1)
        return np.where(((way ** 2).sum(-1) - up ** 2 > BESIDE ** 2) | (up < -2 * INSIDE), np.inf, up)


def _feelers(rig: Rig, count: int, touching: list, skin: Skin):
    """Corners of the shapes that feel the body: (seen from their bone: bones x SAMPLES x 3, the least height each may have)."""
    number = {n: i for i, n in enumerate(rig.bones[:count])}
    at, least = np.zeros((count, SAMPLES, 3)), np.full((count, SAMPLES), -np.inf)
    owners, points = [], []
    for names, lead, verts in touching:           # the bone each corner follows most
        table = np.array([number.get(n, number.get(rig.carried.get(n, ""), -1)) for n in names])
        owner = table[lead]
        owners.append(owner[owner >= 0])
        points.append(verts[owner >= 0])
    if not owners or not sum(map(len, owners)):
        return at, least
    owners, points = np.concatenate(owners), np.concatenate(points).astype("f8")
    height = skin.height(points, skin.near(points))
    fine = height > -INSIDE
    owners, points, height = owners[fine], points[fine], height[fine]
    q, x = turns(rig.places[:count]), rig.places[:count, :3, 3].T
    for i in np.unique(owners):
        mine = np.flatnonzero(owners == i)
        mine = mine[np.linspace(0, len(mine) - 1, min(SAMPLES, len(mine))).astype(int)]
        n = len(mine)
        at[i, :n] = turned(back(q[:, [i]]), points[mine].T - x[:, [i]]).T
        least[i, :n] = np.minimum(height[mine], GAP)
    return at, least


def settle(rig: Rig, stages, touching: list, swing=None) -> dict[str, np.ndarray]:
    """{bone: the way it went}. `stages`: (motion of the skeleton, Skin) one after the other, the first one as the mesh was made;
    `touching`: (names of the bones, the strongest one of each corner, corners) per shape, there too.
    `swing`: places of the bones (3 x bones) -> a sideways pull on each, in shares of gravity."""
    stages = iter(stages)
    motion, skin = next(stages)
    count, j = len(rig.mass), rig.joints
    x, q = rig.places[:, :3, 3].T.copy(), turns(rig.places)
    start = matrices(q, x)
    light = np.concatenate([1 / rig.mass, np.zeros(len(rig.leads))])
    easy = light / ARM ** 2                                      # to turn
    feel, least = _feelers(rig, count, touching, skin)
    feeling = np.isfinite(least).any(1)
    fall = np.zeros((3, count))
    fall[2] = -GRAVITY * rig.fall * STEP ** 2
    if swing:
        fall += swing(x[:, :count]) * GRAVITY * rig.fall * STEP ** 2
    spring = lambda stiff, ease: np.where(stiff > 0, stiff * STEP ** 2 * ease / (1 + stiff * STEP ** 2 * ease), 0)
    rows = []
    for batch in rig.batches:
        a, b = j["a"][batch], j["b"][batch]
        part = {k: v[:, batch] for k, v in j.items() if v.ndim == 2}
        ease = easy[a] + easy[b]
        soft, soft_turn = spring(part["linearStiffness"], light[a] + light[b]), spring(part["angularStiffness"], ease)
        rows.append((a, b, part, soft, soft_turn, easy[a] / ease, easy[b] / ease))
    keep = np.exp(-DAMPING * STEP)
    moved, spun = np.zeros((3, count)), np.zeros((3, count))
    near = None

    def hold():
        for a, b, p, soft, soft_turn, share_a, share_b in rows:
            # turning: the engine counts the angles from b to a
            frame = times(q[:, a], p["turn_a"])
            way = times(back(frame), times(q[:, b], p["turn_b"]))
            way = np.where(way[0] < 0, -way, way)
            sine = np.sqrt((way[1:] ** 2).sum(0))
            angle = -way[1:] * (2 * np.arctan2(sine, way[0]) / np.maximum(sine, 1e-9))
            inside = np.clip(angle, p["angularLowerLimit"], p["angularUpperLimit"])
            fix = turned(frame, angle - inside + (inside - p["angularEquilibrium"]) * soft_turn)
            q[:, a], q[:, b] = nudged(q[:, a], -fix * share_a), nudged(q[:, b], fix * share_b)
            # place
            frame = times(q[:, a], p["turn_a"])
            arm_a, arm_b = turned(q[:, a], p["at_a"]), turned(q[:, b], p["at_b"])
            off = turned(back(frame), x[:, b] + arm_b - x[:, a] - arm_a)
            inside = np.clip(off, p["linearLowerLimit"], p["linearUpperLimit"])
            fix = turned(frame, off - inside + (inside - p["linearEquilibrium"]) * soft)
            size = np.sqrt((fix * fix).sum(0))
            n = fix / np.maximum(size, 1e-9)
            twist_a, twist_b = cross(arm_a, n), cross(arm_b, n)
            push = size / (light[a] + light[b] + easy[a] * (twist_a ** 2).sum(0) + easy[b] * (twist_b ** 2).sum(0))
            x[:, a] += n * push * light[a]
            x[:, b] -= n * push * light[b]
            q[:, a], q[:, b] = nudged(q[:, a], twist_a * push * easy[a]), nudged(q[:, b], -twist_b * push * easy[b])

    def touch(look: bool):
        """The corner that is deepest in the body pushes its bone out."""
        nonlocal near
        if not feeling.any():
            return
        some = np.flatnonzero(feeling)
        arms = np.stack([turned(q[:, some], feel[some, k].T) for k in range(SAMPLES)])             # samples x 3 x bones
        points = (arms + x[:, some]).transpose(2, 0, 1)
        if look or near is None:
            near = skin.near(points)
        deep = least[some] - skin.height(points, near)
        sunk = np.minimum(least[some], GAP) + skin.floor - points[:, :, 2]
        floor = sunk > deep
        deep = np.where(floor, sunk, deep)
        worst, at = deep.argmax(1), np.arange(len(some))
        hit = np.flatnonzero(deep[at, worst] > 0)
        if not len(hit):
            return
        some, worst, at = some[hit], worst[hit], at[hit]
        n, arm = np.where(floor[at, worst], [[0], [0], [1]], skin.normals[near[at, worst]].T), arms[worst, :, at].T
        twist = cross(arm, n)
        push = np.minimum(deep[at, worst], 1.0) / (light[some] + easy[some] * (twist ** 2).sum(0))
        x[:, some] += n * push * light[some]
        q[:, some] = nudged(q[:, some], twist * push * easy[some])

    def steps(most: int, quiet: float = 0.0):
        nonlocal moved, spun
        for i in range(most):
            before, faced = x[:, :count].copy(), q[:, :count].copy()
            x[:, :count] += moved * keep + fall
            q[:, :count] = nudged(faced, spun * keep)
            hold()
            touch(i % 5 == 0)
            moved = x[:, :count] - before
            way = times(q[:, :count], back(faced))
            spun = 2 * way[1:] * np.sign(way[0])
            fastest = np.sqrt((moved ** 2).sum(0).max())
            if fastest > 4:                                      # a snag: no throwing about
                moved, spun = moved * 4 / fastest, spun * 4 / fastest
            if i > 60 and fastest < quiet:
                break

    for motion, skin in stages:                                  # `touch` goes by the skin of the moment
        near = None
        held = np.array([motion.get(n, np.eye(4)) for n in rig.leads]).reshape(-1, 4, 4) @ rig.places[count:]
        x[:, count:], q[:, count:] = held[:, :3, 3].T, turns(held) if len(held) else q[:, count:]
        steps(STAGE_STEPS)
    steps(REST_STEPS, QUIET)
    for i in range(TIGHTEN):                                      # joints as tight as the engine's
        hold()
        touch(i % 5 == 0)
    ways = matrices(q, x)[:count] @ np.linalg.inv(start[:count])
    if not np.isfinite(ways).all():
        return {}
    out = dict(zip(rig.bones, ways))
    return out | {name: out[up] for name, up in rig.carried.items()}
