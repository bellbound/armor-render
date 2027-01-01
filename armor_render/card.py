"""Python on the strong graphics card.

On a PC with two cards Windows gives python.exe the weak one. Only a program that exports a certain name gets the strong
one, so a tiny launcher (card.c) is built once with this PC's Visual Studio and the command runs again inside it.
Only for running from source: armor-render.exe exports that name itself."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
INSIDE = "ARMOR_RENDER_CARD"           # set in the launcher's environment, so it starts itself only once


def _newest(path: Path) -> Path:
    return max((p for p in path.iterdir() if p.is_dir()), key=lambda p: [int(n) if n.isdigit() else 0 for n in p.name.split(".")])


def launcher(folder: Path) -> Path | None:
    """The launcher for this very Python, kept in `folder`; None when it cannot be built."""
    exe = folder / f"python-card-{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}.exe"
    if exe.exists():
        return exe
    programs, base = Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")), Path(sys.base_prefix)
    part = exe.with_name(f"{exe.stem}-{os.getpid()}.exe")
    try:
        where = [programs / "Microsoft Visual Studio/Installer/vswhere.exe", "-latest", "-products", "*", "-property", "installationPath"]
        studio = subprocess.run(where, capture_output=True, text=True, check=True).stdout.strip()
        tools, kit = _newest(Path(studio) / "VC/Tools/MSVC"), programs / "Windows Kits/10"
        headers, libs = _newest(kit / "Include"), _newest(kit / "Lib")
        include = [tools / "include", *(headers / name for name in ("ucrt", "um", "shared")), base / "include"]
        lib = [tools / "lib/x64", libs / "ucrt/x64", libs / "um/x64", base / "libs"]
        exe.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([tools / "bin/Hostx64/x64/cl.exe", "/nologo", "/O1", "/MD", HERE / "card.c", f"/Fo{part.with_suffix('.obj')}", f"/Fe{part}"],
                       env=os.environ | {"INCLUDE": os.pathsep.join(map(str, include)), "LIB": os.pathsep.join(map(str, lib))},
                       cwd=exe.parent, capture_output=True, check=True)
        part.replace(exe)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        if not exe.exists():           # else another one was faster
            print(f"no launcher for the strong graphics card, drawing with the one Windows gives: {error}", file=sys.stderr)
            return None
    finally:
        for suffix in (".exe", ".obj", ".lib", ".exp"):
            part.with_suffix(suffix).unlink(missing_ok=True)
    return exe


def again(arguments: list[str], folder: Path, paths: tuple[str, ...] = ()) -> int | None:
    """Runs Python with these arguments in the launcher and gives its exit code. None: we are in it already, or have none."""
    if os.name != "nt" or os.environ.get(INSIDE):
        return None
    exe = launcher(folder)
    if not exe:
        return None
    env = os.environ | {INSIDE: "1", "PYTHONHOME": sys.base_prefix, "PYTHONPATH": os.pathsep.join([str(HERE.parent), *paths, *filter(None, sys.path)]),
                        "PATH": os.pathsep.join([sys.base_prefix, os.environ.get("PATH", "")])}
    child = subprocess.Popen([str(exe), *arguments], env=env)
    while True:
        try:
            return child.wait()
        except KeyboardInterrupt:      # Ctrl+C reaches both; the child decides how to end
            pass
