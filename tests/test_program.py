"""The command line and the requests over pipes, as a user starts them. ARMOR_RENDER_EXE: test that program instead of the source."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from game import install, mesh, put
from PIL import Image

EXE = os.environ.get("ARMOR_RENDER_EXE")
PROGRAM = [EXE] if EXE else [sys.executable, "-m", "armor_render"]


def start(*arguments, lines=None):
    return subprocess.run([*PROGRAM, *map(str, arguments)], input=lines, capture_output=True, text=True, encoding="utf-8", timeout=120,
                          cwd=Path(__file__).resolve().parents[1])


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = install(tmp_path_factory.mktemp("made up"))
    if "no graphics card" in (said := start("measure", "--data", out, "--armor", "Skyrim.esm|0x800").stderr):
        pytest.skip(said)
    return out


def test_draw_and_measure(data, tmp_path):
    out = tmp_path / "ä b.png"
    done = start("draw", "--data", data, "--armor", "Skyrim.esm|0x800", "--out", out, "--size", "400x200", "--views", "front,45:10,side")
    assert (done.returncode, done.stdout) == (0, "") and Image.open(out).size == (400, 200)
    assert done.stderr == "" and [p.name for p in tmp_path.iterdir()] == [out.name]
    told = json.loads(start("measure", "--data", data, "--armor", "Skyrim.esm|0x800").stdout)["measurement"]
    assert told["covered"]["chest"] > 0.98 and len(told["geometry"]) == 16 and told["colors"][0][0] > 2 * told["colors"][0][1]


def test_a_mesh_on_disk_brings_its_mod(data, tmp_path):
    put(tmp_path, "Mod/meshes/a/b.nif", mesh(texture="textures/mine.dds"))
    done = start("draw", "--data", data, "--mesh", tmp_path / "Mod/meshes/a/b.nif", "--out", tmp_path / "x.png")
    assert done.returncode == 0 and "texture not found: textures/mine.dds" in done.stderr


@pytest.mark.parametrize("arguments, why", [
    (["--armor", "Skyrim.esm|0x9999"], "no such armor"), (["--mesh", "a/none.nif"], "mesh not found"), ([], "give --armor or --mesh"),
    (["--armor", "Skyrim.esm|0x800", "--pose", "gone.hkx"], "no pose file"), (["--armor", "Skyrim.esm|0x800", "--size", "9x9"], "width"),
    (["--mesh", "meshes/clothes/children/a.nif"], "child")])
def test_mistakes_are_explained(data, tmp_path, arguments, why):
    done = start("draw", "--data", data, "--out", tmp_path / "x.png", *arguments)
    assert done.returncode == 1 and why in done.stderr and "Traceback" not in done.stderr and not list(tmp_path.iterdir())


def test_wrong_folders_are_explained(tmp_path):
    for arguments, why in ((["--data", tmp_path], "Skyrim.esm"), (["--instance", tmp_path], "ModOrganizer.ini"), ([], "--instance")):
        done = start("measure", *arguments, "--armor", "Skyrim.esm|0x800")
        assert done.returncode == 1 and why in done.stderr and "Traceback" not in done.stderr


def test_serve(data, tmp_path):
    asks = [{"id": i, "armor": "Skyrim.esm|0x800", "measure": True, "width": 200, "height": 100, **more} for i, more in enumerate((
        {"out": str(tmp_path / "a.png")}, {"png": True}, {"armor": "Skyrim.esm|0x1"}, {"out": "a.png"}, {"wide": 1}, {"views": [[30, 95]]}, {}))]
    lines = [json.dumps(ask) for ask in asks]
    done = start("serve", "--data", data, lines="\n".join([*lines[:3], "nonsense", *lines[3:]]) + "\n")
    hello, *answers = map(json.loads, done.stdout.splitlines())
    assert hello["ready"] and hello["protocol"] == 1 and done.returncode == 0
    assert [(a["id"], a["ok"]) for a in answers] == [(0, True), (1, True), (2, False), (None, False), (3, False), (4, False), (5, False), (6, True)]
    assert (tmp_path / "a.png").is_file() and answers[1]["png"].startswith("iVBOR") and answers[0]["measurement"] == answers[1]["measurement"]
    assert "full path" in answers[4]["error"] and "wide" in answers[5]["error"] and "png" not in answers[7] and answers[7]["measurement"]["colors"] == []
