"""Which file wins, and that nothing is read from elsewhere."""
import pytest
from game import bsa, install, plugin, put

from armor_render.files import Files, inside


def test_loose_before_archive_and_the_first_mod_wins(tmp_path):
    data = install(tmp_path)
    assert Files.folders([], data).read("Meshes\\Clothes\\plain.nif").startswith(b"Gamebryo")
    for mod in ("A", "B"):
        put(tmp_path, f"{mod}/meshes/clothes/plain.nif", mod.encode())
    files = Files.folders([tmp_path / "A", tmp_path / "B"], data)
    assert files.read("meshes/clothes/plain.nif") == b"A" and files.where("meshes/clothes/plain.nif") == tmp_path / "A"
    assert files.read("meshes/none.nif") is None


def test_a_plugin_brings_its_archive(tmp_path):
    data = install(tmp_path)
    (tmp_path / "A").mkdir()
    plugin(tmp_path / "A/Mine.esp", [], ["Skyrim.esm"])
    bsa(tmp_path / "A/Mine.bsa", {"meshes/mine.nif": b"mine"})
    files = Files.folders([tmp_path / "A"], data)
    assert [p.name for p in files.plugins] == ["Skyrim.esm", "Mine.esp"] and files.read("meshes/mine.nif") == b"mine"


def test_an_instance_goes_by_its_profile(tmp_path):
    data, mo = install(tmp_path), tmp_path / "mo"
    put(mo, "ModOrganizer.ini", f"[General]\ngamePath=@ByteArray({str(data.parent)})\nselected_profile=@ByteArray(P)\n".replace("\\", "\\\\").encode())
    put(mo, "profiles/P/modlist.txt", b"# made by hand\n+B\n-Off\n+A\n")
    put(mo, "profiles/P/plugins.txt", b"*One.esp\nTwo.esp\n")
    put(mo, "profiles/P/loadorder.txt", b"Skyrim.esm\nTwo.esp\nOne.esp\n")
    for mod in ("A", "B", "Off"):
        put(mo, f"mods/{mod}/meshes/a.nif", mod.encode())
    for name in ("One", "Two"):
        plugin(mo / f"mods/A/{name}.esp", [])
    files = Files.instance(mo)
    assert files.read("meshes/a.nif") == b"B" and [p.name for p in files.plugins] == ["Skyrim.esm", "One.esp"]
    with pytest.raises(FileNotFoundError, match="there are: P"):
        Files.instance(mo, "Q")
    with pytest.raises(FileNotFoundError, match="ModOrganizer.ini"):
        Files.instance(tmp_path)


def test_settings_below_skse_are_found_and_nothing_outside(tmp_path):
    data = install(tmp_path)
    put(tmp_path, "A/skse/plugins/hair.xml", b"<system/>")
    put(tmp_path, "secret.txt", b"no")
    files = Files.folders([tmp_path / "A"], data)
    assert files.read("SKSE\\Plugins\\hair.xml") == b"<system/>"
    for out in ("skse/../../secret.txt", "../secret.txt", str(tmp_path / "secret.txt")):
        assert files.read(out) is None
    assert inside(tmp_path / "A", "../secret.txt") is None
