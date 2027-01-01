"""From an armor record to its meshes."""
import pytest
from game import CHILD_RACE, NORD, WOLF, addon, armor, form, install, mesh, plugin, put, sub, swap, texture_set

from armor_render.files import Files
from armor_render.mesh import NothingToDraw
from armor_render.model import FEMALE, MALE
from armor_render.records import Armory, RecordError

MINE = 0x01000000


@pytest.fixture
def armory(tmp_path):
    data, mod = install(tmp_path), tmp_path / "Mod"
    for name in ("coat_0", "coat_1", "coatf_1", "kids/a", "hat"):
        put(mod, f"meshes/my/{name}.nif", mesh())
    put(mod, "meshes/my/flat.nif", mesh((0, 0, 0), (1, 1, 1)).replace(b"Shirt", b"Plane"))
    plugin(mod / "Mine.esp", [
        armor(MINE | 0x10, "Coat", [MINE | 0x20], packed=True),
        addon(MINE | 0x20, "my\\coat_0.nif", "my\\coatf_0.nif", weights=(1, 1), swaps=swap("Shirt", MINE | 0x30), packed=True),
        texture_set(MINE | 0x30, "My\\Blue.dds"),
        armor(MINE | 0x11, "CoatCopy", [], 4, sub("TNAM", form(MINE | 0x10))),
        armor(MINE | 0x12, "Cub", [MINE | 0x22]), addon(MINE | 0x22, "my\\hat.nif", race=CHILD_RACE),
        armor(MINE | 0x13, "ChildHat", [MINE | 0x23]), addon(MINE | 0x23, "my\\hat.nif"),
        armor(MINE | 0x14, "Saddle", [MINE | 0x24]), addon(MINE | 0x24, "my\\hat.nif", race=WOLF),
        armor(MINE | 0x15, "Nothing", []),
        armor(MINE | 0x16, "Hat", [MINE | 0x26], 2), addon(MINE | 0x26, "my\\hat.nif", race=NORD, slots=2),
        armor(0x800, "ClothesPlain", [MINE | 0x26]),
    ], ["Skyrim.esm"])
    return Armory(Files.folders([mod], data))


def test_meshes_weights_and_texture_sets(armory):
    man, woman = armory.look("Mine.esp|0x10", MALE), armory.look("mine.esp|FE000010")
    assert [p.mesh for p in man.parts] == ["meshes/my/coat_1.nif"] and man.slots == 4
    assert man.parts[0].swaps[0].textures[0] == "textures/my/blue.dds"
    assert [p.mesh for p in woman.parts] == ["meshes/my/coatf_1.nif"] and woman.sex == FEMALE and not woman.parts[0].swaps
    assert armory.look("Mine.esp|0x11", MALE) == man                        # through its template


def test_the_last_plugin_wins(armory):
    look = armory.look("Skyrim.esm|0x800")
    assert [p.mesh for p in look.parts] == ["meshes/my/hat.nif"] and look.sex == MALE


@pytest.mark.parametrize("number, why", [("0x12", "child"), ("0x13", "child"), ("0x14", "creatures"), ("0x15", "no mesh")])
def test_what_is_not_drawn(armory, number, why):
    with pytest.raises(NothingToDraw, match=why):
        armory.look(f"Mine.esp|{number}")


@pytest.mark.parametrize("piece, why", [("Mine.esp|0x99", "no such armor"), ("Gone.esp|0x1", "not in the load order"), ("Iron Armor", "named like")])
def test_what_is_not_there(armory, piece, why):
    with pytest.raises(RecordError, match=why):
        armory.look(piece)
