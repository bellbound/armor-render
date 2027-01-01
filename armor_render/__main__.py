"""The command line: armor-render draw | measure | serve."""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")        # numpy takes all cores else; has to be set before it is loaded

import argparse
import json
import sys
from pathlib import Path

from . import __version__

ABOUT = """Draws Skyrim armors, hair and bodies without the game, and measures what they cover.

It reads your game's files, mods included, and never changes them. It writes only the picture you ask for."""
EXAMPLES = """examples:
  armor-render draw --instance D:\\MO2 --armor "Skyrim.esm|0x12E46" --out iron.png
  armor-render draw --data "D:\\Steam\\steamapps\\common\\Skyrim Special Edition\\Data" --mod D:\\Downloads\\MyArmor
                    --mesh armor\\mine\\cuirass_1.nif --slots 32 --out mine.png
  armor-render draw --instance D:\\MO2 --armor "Skyrim.esm|0x12E46" --pose D:\\poses\\stand.hkx@2.5 --out pose.png
  armor-render measure --instance D:\\MO2 --armor "Skyrim.esm|0x12E46" --sex male
"""


class Wrong(Exception):
    """Something the user can put right; the message says what."""


def parser() -> argparse.ArgumentParser:
    files = argparse.ArgumentParser(add_help=False)
    group = files.add_argument_group("where the game's files are (one of --instance and --data)")
    group.add_argument("--instance", type=Path, metavar="FOLDER", help="a Mod Organizer 2 instance: the folder with ModOrganizer.ini")
    group.add_argument("--profile", help="its profile; default: the one selected in Mod Organizer")
    group.add_argument("--data", type=Path, metavar="FOLDER", help="the game's Data folder, for a game without Mod Organizer")
    group.add_argument("--mod", type=Path, action="append", default=[], metavar="FOLDER",
                       help="a mod that is not installed, unpacked: lies over everything else; repeat for more, the first one wins")
    group.add_argument("--threads", type=int, default=6, metavar="N", help="reads and fits this many pieces at once (default: 6)")

    what = argparse.ArgumentParser(add_help=False)
    group = what.add_argument_group("what to draw (at least one --armor or --mesh; several are worn together)")
    group.add_argument("--armor", action="append", default=[], metavar="PLUGIN|ID",
                       help='an armor record, like "Skyrim.esm|0x12E46": the plugin that defines it, and its id without the first two digits')
    group.add_argument("--mesh", action="append", default=[], metavar="NIF", help="a mesh: its path below Data, or a file in the meshes folder of a mod")
    group.add_argument("--slots", help="body slots the --mesh takes, like 32,34: what of the body it hides; default: what the mesh says itself")
    group.add_argument("--sex", choices=("female", "male"), help="default: what the armor is made for, women first")

    top = argparse.ArgumentParser(prog="armor-render", description=ABOUT, epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    top.add_argument("--version", action="version", version=__version__)
    commands = top.add_subparsers(dest="command", required=True, metavar="command")
    draw = commands.add_parser("draw", parents=[files, what], help="a picture of a piece, from the front and from behind")
    draw.add_argument("--out", type=Path, required=True, metavar="FILE", help="the picture to write: .png, .jpg or .webp")
    draw.add_argument("--size", default="1024x768", metavar="WxH", help="of the whole picture (default: 1024x768)")
    draw.add_argument("--views", default="front,back", help='side by side: front, back, side, or degrees around:from above like "45:10" (default: front,back)')
    draw.add_argument("--pose", metavar="HKX", help="an animation file to pose the body by; @2.5 behind it: at that second; default: its middle")
    draw.add_argument("--tint", metavar="R,G,B", help="the colour hair is dyed in, each from 0 to 1")
    draw.add_argument("--figure", action="store_true", help="from head to toe, however small the piece")
    commands.add_parser("measure", parents=[files, what], help="what a piece covers, its colours, fit and hashes, as JSON",
                        description="Prints one JSON object; README.md says what the numbers mean.")
    commands.add_parser("serve", parents=[files], help="stays open: takes requests as JSON lines on stdin, answers on stdout",
                        description="One JSON object per line; README.md describes them. Ends when stdin closes.")
    return top


def numbers(text: str, name: str, kind=float, between: str = ",") -> list:
    try:
        return [kind(n) for n in text.split(between)]
    except ValueError:
        raise Wrong(f"--{name} {text}: not understood") from None


def view(text: str):
    return text if text in ("front", "back", "side") else numbers(text, "views", between=":")


def on_disk(mesh: str) -> tuple[Path | None, str]:
    """(the mod folder, the path below it) of a mesh given as a file; (None, as given) for a path below Data."""
    path = Path(mesh)
    if not path.is_file():
        return None, mesh
    path = path.resolve()
    at = next((i for i, part in enumerate(path.parts) if part.lower() == "meshes"), None)
    if at is None:
        raise Wrong(f"{mesh}: a mesh has to lie in a folder named meshes, or its textures cannot be found")
    return Path(*path.parts[:at]), "/".join(path.parts[at:])


def opened(args, extra: list[Path]):
    """The load order the options name."""
    from .files import Files
    mods = [*extra, *args.mod]
    if bool(args.instance) == bool(args.data):
        raise Wrong("give either --instance (Mod Organizer 2) or --data (the game's Data folder)")
    if args.profile and args.data:
        raise Wrong("--profile belongs to --instance")
    for folder in mods:
        if not folder.is_dir():
            raise Wrong(f"--mod {folder}: no such folder; an archive has to be unpacked first")
    if args.data:
        return Files.folders(mods, args.data)
    layers, data, order, archives = Files.setup(args.instance, args.profile)
    own = [p.name for folder in mods for p in sorted(folder.iterdir()) if p.suffix.lower() in (".esm", ".esp", ".esl")]
    return Files([*mods, *layers], data, [*order, *own], archives, unbuilt=bool(mods))


def run(args) -> int:
    asked, extra = {}, []
    if args.command != "serve":
        if not args.armor and not args.mesh:
            raise Wrong("nothing to draw: give --armor or --mesh")
        found = [on_disk(mesh) for mesh in args.mesh]
        extra = list(dict.fromkeys(folder for folder, _ in found if folder))
        asked = {"armor": args.armor, "mesh": [mesh for _, mesh in found], "sex": args.sex}
        if args.slots:
            asked["slots"] = numbers(args.slots, "slots", int)
    if args.command == "draw":
        size = numbers(args.size.lower(), "size", int, "x")
        if len(size) != 2:
            raise Wrong(f"--size {args.size}: give it like 1024x768")
        asked |= {"out": str(args.out.resolve()), "width": size[0], "height": size[1], "views": [view(v) for v in args.views.split(",")],
                  "pose": args.pose, "figure": args.figure, "tint": numbers(args.tint, "tint") if args.tint else None}
    elif args.command == "measure":
        asked |= {"png": True, "measure": True}            # the colours are taken from a picture

    files = opened(args, extra)
    import moderngl

    from .serve import WRONG, Studio, explained, over_pipes
    try:
        studio = Studio(files, max(1, args.threads))
    except moderngl.Error as error:
        raise Wrong(f"no graphics card with OpenGL 3.3 or newer: {error}") from error
    if args.command == "serve":
        over_pipes(studio)
        return 0
    try:
        answer = studio.once(asked)
    except WRONG as error:
        raise Wrong(explained(error)) from error
    for name, said in (("lost", "texture not found"), ("missing", "left out")):
        for one in answer[name]:
            print(f"{said}: {one}", file=sys.stderr)
    if args.command == "measure":
        print(json.dumps({name: answer[name] for name in ("sex", "look", "measurement")}, indent=2))
    return 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    args = parser().parse_args()
    try:
        return run(args)
    except (Wrong, OSError) as error:
        print(f"armor-render: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
