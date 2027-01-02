"""Packs the program with PyInstaller and looks for traces of this machine in the result. Started by build.ps1."""
from __future__ import annotations

import getpass
import hashlib
import io
import marshal
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK, DIST = ROOT / "work/build", ROOT / "dist"
NAME = "armor-render"
DOWNLOAD = "Skyrim-Actor-Renderer"
SOURCE = "https://files.pythonhosted.org/packages/63/41/f90302845945abd4ed647933ff5ee7c6ac93983187be67f897b6cb613331/pyinstaller-6.22.3.tar.gz"
SOURCE_SHA256 = "05eb2f5615503e72939a7224d68b4aff572c6b0438ee4a17d0a4b481f399362d"
EXCLUDED = ("tkinter", "setuptools", "pytest", "sqlite3", "ssl", "_hashlib", "OpenGL_accelerate", "OpenGL.GLUT",
            "OpenGL.GLE", "PIL.ImageTk", "PIL.ImageFont", "PIL.ImageCms", "PIL._avif", "PIL.AvifImagePlugin", "moderngl_window")
UNUSED = re.compile(r"(freeglut|gle)[^/\\]*\.dll$", re.I)            # PyOpenGL's helpers, not needed here


def run(*command, **more) -> None:
    subprocess.run([str(c) for c in command], check=True, **more)


def strong_card_bootloader() -> None:
    """PyInstaller's own start program, compiled with card.c in it."""
    import PyInstaller
    there = Path(PyInstaller.__file__).parent / "bootloader/Windows-64bit-intel"
    if (there / "with-card").exists():
        return
    data = urllib.request.urlopen(SOURCE).read()
    if (found := hashlib.sha256(data).hexdigest()) != SOURCE_SHA256 or metadata.version("pyinstaller") not in SOURCE:
        raise SystemExit(f"PyInstaller's source is not the one we know: sha256 {found}")
    source = WORK / SOURCE.rsplit("/", 1)[1].removesuffix(".tar.gz")
    shutil.rmtree(source, ignore_errors=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as packed:
        packed.extractall(WORK, filter="data")
    shutil.copy(ROOT / "build/card.c", source / "bootloader/src/pyi_card.c")
    system = Path(os.environ["SystemRoot"])                     # Visual Studio's setup trips over some folders on a full PATH
    path = os.pathsep.join(map(str, (system / "System32", system, system / "System32/WindowsPowerShell/v1.0")))
    run(sys.executable, "./waf", "distclean", "all", "--target-arch=64bit", "-j2", cwd=source / "bootloader",
        env={k: v for k, v in os.environ.items() if k.upper() != "PATH"} | {"PATH": path})
    for made in (source / "PyInstaller/bootloader/Windows-64bit-intel").glob("*.exe"):
        shutil.copy(made, there / made.name)
    (there / "with-card").touch()


def pack(version: str) -> Path:
    start = WORK / "start.py"
    start.write_text("from armor_render.__main__ import main\nraise SystemExit(main())\n")
    shutil.rmtree(WORK / "out", ignore_errors=True)
    run(sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--log-level", "WARN", "--onedir", "--console", "--name", NAME, "--paths", ROOT,
        "--distpath", WORK / "out", "--workpath", WORK / "pyinstaller", "--specpath", WORK, *(f"--exclude-module={m}" for m in EXCLUDED), start,
        cwd=WORK, env=os.environ | {"PYTHONHASHSEED": "1"})
    folder = WORK / "out" / NAME
    for path in [p for p in folder.rglob("*") if UNUSED.search(p.name)]:
        path.unlink()
    unpack_library(folder / "_internal")
    for name in ("LICENSE", "README.md", "THIRD-PARTY.md"):
        shutil.copy(ROOT / name, folder / name)
    shutil.copy(ROOT / "armor_render/pynifly/LICENSE", folder / "LICENSE-PyNifly")
    licences(folder / "licenses")
    return folder


def unpack_library(internal: Path) -> None:
    """Python's own modules as files: Nexus Mods quarantines an archive in an archive. Python looks in this folder too."""
    with zipfile.ZipFile(internal / "base_library.zip") as packed:
        packed.extractall(internal)
    (internal / "base_library.zip").unlink()


def licences(to: Path) -> None:
    """The licence texts the packed libraries come with."""
    for package in ("numpy", "scipy", "moderngl", "glcontext", "PyOpenGL", "pillow", "lz4", "pyinstaller"):
        texts = [f for f in metadata.files(package) or [] if re.match(r"(licen[sc]e|copying|notice)", f.name, re.I)]
        if not texts:
            print(f"note: {package} brings no licence text; THIRD-PARTY.md names it")
        for i, text in enumerate(texts):
            to.mkdir(exist_ok=True)
            shutil.copy(text.locate(), to / f"{package}{f'-{i + 1}' if i else ''}.txt")
    python = Path(sys.base_prefix) / "LICENSE.txt"
    shutil.copy(python, to / "Python.txt")


def contents(folder: Path):
    """(name, bytes) of every file, and of every module packed in the exe or in an archive."""
    from PyInstaller.archive.readers import CArchiveReader, ZlibArchiveReader
    for path in folder.rglob("*"):
        if path.is_file():
            yield str(path.relative_to(folder)), path.read_bytes()
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as packed:
                for name in packed.namelist():
                    yield f"{path.name}/{name}", packed.read(name)
    exe = CArchiveReader(str(folder / f"{NAME}.exe"))
    for name in exe.toc:
        yield f"exe/{name}", exe.extract(name)
        if name.endswith(".pyz"):
            (WORK / "modules.pyz").write_bytes(exe.extract(name))
            modules = ZlibArchiveReader(str(WORK / "modules.pyz"))
            for module in modules.toc:
                if (code := modules.extract(module)) is not None:
                    yield f"exe/{module}", code if isinstance(code, bytes) else marshal.dumps(code)


def traces(folder: Path) -> list[str]:
    """Where this machine's user or folders are named."""
    words = {getpass.getuser(), str(Path.home()), str(ROOT), os.environ.get("COMPUTERNAME", ""), os.environ.get("USERDOMAIN", "")}
    words |= {w.replace("\\", "/") for w in words} | {w.replace("\\", "\\\\") for w in words}
    words |= set(filter(None, os.environ.get("ARMOR_RENDER_FORBIDDEN", "").split(";")))
    forms = [form for w in words if len(w) > 2 for form in (w.lower().encode(), w.lower().encode("utf-16-le"))]
    at_edge = lambda data, form: re.search(rb"(?<![a-z])" + re.escape(form) + rb"(?![a-z])", data)
    out, others = [], set()
    for name, data in contents(folder):
        low = data.lower()
        out += [f"{name}: {form.decode('latin-1')}" for form in forms if form in low and at_edge(low, form)]
        others |= set(re.findall(rb"[a-z]:[\\/]+users[\\/]+([\w.-]+)", low))
    print("home folders named, from whoever built the libraries:", ", ".join(sorted(o.decode() for o in others)) or "none")
    return out


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    DIST.mkdir(exist_ok=True)
    version = re.search(r'__version__ = "(.+?)"', (ROOT / "armor_render/__init__.py").read_text())[1]
    if "--stock-bootloader" not in sys.argv:
        strong_card_bootloader()
    folder = pack(version)
    if found := traces(folder):
        print("traces of this machine, nothing packed:", *found[:40], sep="\n  ")
        return 1
    size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as packed:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                packed.write(path, f"{NAME}/{path.relative_to(folder)}")
    target = DIST / f"{DOWNLOAD}-{version}.zip"
    target.write_bytes(out.getvalue())
    print(f"{target}: {target.stat().st_size >> 20} MB, unpacked {size >> 20} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
