"""Reading, fitting and hashing meshes: no graphics card needed."""
import warnings

import numpy as np
import pytest
from nifs import LE, Nif, box, world
from nifs import dds as texture

from armor_render import dds
from armor_render.measure import hashes
from armor_render.mesh import Fitting, NothingToDraw, dummy, sound
from armor_render.model import MALE, REGIONS, Look, Part, Swap
from armor_render.nif import Nif as Read

CHEST, OVER = 1 << 2, 1 << 16              # slot 32 hides the whole body of these tests, slot 46 is worn over it
PLATE = box((-12, 6, 80), (12, 7, 120))


def look(*meshes, slots=CHEST, sex=MALE, swaps=()):
    return Look(tuple(Part(m, slots, tuple(swaps)) for m in meshes), sex, slots)


def armor(files, path="meshes/a.nif", parts=(("Plate", *PLATE),), diffuse="textures/red.dds", slots=CHEST, **more):
    nif = Nif()
    shader = nif.material(diffuse, **more)
    files[path] = nif.bytes(nif.node("Root", [nif.shape(*part, shader) for part in parts]))
    return look(path, slots=slots)


def test_reads_a_mesh():
    nif = Nif()
    uv = np.linspace(0, 1, 16).reshape(8, 2)
    shape = nif.shape("Plate", *PLATE, nif.material("textures/red.dds"), nif.cutout(128), uv)
    found = Read(nif.bytes(nif.node("Root", [shape], extra=[nif.attach("SHIELD")])))
    plate, = found.shapes
    assert (plate.name, found.attach, found.failed) == ("Plate", "SHIELD", [])
    np.testing.assert_allclose(plate.verts, PLATE[0])
    np.testing.assert_array_equal(plate.tris, PLATE[1])
    np.testing.assert_allclose(plate.uv, uv, atol=1e-3)
    assert plate.material.textures[0] == "textures/red.dds" and plate.material.test == pytest.approx(128 / 255)


def test_a_mesh_that_is_no_mesh_says_so():
    files = world()
    files["meshes/bad.nif"] = b"nonsense\n" * 9
    for path, reason in (("meshes/bad.nif", "not readable"), ("meshes/none.nif", "not found")):
        with pytest.raises(NothingToDraw, match=reason):
            Fitting(files).dress(look(path))


def test_the_body_stands_on_the_bones_of_the_skeleton():
    body, = Fitting(world()).mannequin(MALE)
    np.testing.assert_allclose([body.verts.min(0), body.verts.max(0)], [(-10, -5, 40), (10, 5, 120)], atol=1e-3)
    assert {REGIONS[i] for i in body.regions} == {"pelvis", "chest"}


def test_weights_that_are_no_numbers_do_no_harm():
    np.testing.assert_allclose(sound(np.array([[np.nan, np.nan, 0, 0], [0, 0, 0, 0], [1, 3, 0, 0]])), [[1, 0, 0, 0], [1, 0, 0, 0], [.25, .75, 0, 0]])
    files, nif = world(), Nif(LE)
    bone = nif.node("NPC Spine2 [Spn2]")
    shape = nif.skinned("Helmet", *box((-5, -5, 0), (5, 5, 9)), nif.material("textures/red.dds"), [bone], [0, None, 0, 0, 0, 0, 0, 0])
    files["meshes/odd.nif"] = nif.bytes(nif.node("Root", [bone, shape]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        piece, = Fitting(files).dress(look("meshes/odd.nif")).pieces
    np.testing.assert_allclose([piece.verts.min(0), piece.verts.max(0)], [(-5, -5, 90), (5, 5, 99)], atol=1e-3)


@pytest.mark.parametrize("inner", ["Grip", "SHIELD"])
def test_a_shield_stands_upright_whatever_its_nodes_are_called(inner):
    files, nif = world(), Nif()
    shape = nif.shape("Disc", *box((-20, -20, 0), (20, 20, 2)), nif.material("textures/red.dds"))
    files["meshes/shield.nif"] = nif.bytes(nif.node("Root", [nif.node(inner, [shape])], extra=[nif.attach("SHIELD")]))
    dressed = Fitting(files).dress(look("meshes/shield.nif", slots=1 << 9))
    assert dressed.alone and not dressed.body
    np.testing.assert_allclose(np.ptp(dressed.pieces[0].verts, 0), (40, 2, 40), atol=1e-3)


def test_what_hangs_on_a_bone_without_a_skin_goes_there():
    files, nif = world(), Nif()
    shape = nif.shape("Brooch", *box((0, 0, 0), (1, 1, 1)), nif.material("textures/red.dds"))
    files["meshes/brooch.nif"] = nif.bytes(nif.node("Root", [shape], extra=[nif.attach("NPC Spine2 [Spn2]")]))
    np.testing.assert_allclose(Fitting(files).dress(look("meshes/brooch.nif")).pieces[0].verts.min(0), (0, 0, 90), atol=1e-3)


@pytest.mark.parametrize("path", ["meshes/clothes/childrenclothes/a.nif", "meshes/npcs/val/young/a.nif", "meshes/kids/a.nif"])
def test_nothing_for_children(path):
    files = world()
    with pytest.raises(NothingToDraw, match="child"):
        Fitting(files).dress(armor(files, path))


def test_hidden_shapes_are_left_out_and_faded_ones_are_shown():
    files, nif = world(), Nif()
    shader = nif.material("textures/red.dds")
    files["meshes/a.nif"] = nif.bytes(nif.node("Root", [nif.shape("Seen", *PLATE, shader), nif.shape("Off", *PLATE, shader, hidden=True)]))
    assert [p.name for p in Fitting(files).dress(look("meshes/a.nif")).pieces] == ["Seen"]
    bound = Fitting(files).dress(armor(files, "meshes/bound.nif", alpha=0.0)).pieces       # a bound shield before its magic
    assert [p.material.alpha for p in bound] == [1.0]


def test_skin_in_an_armor_is_mannequin():
    files = world()
    piece, = Fitting(files).dress(armor(files, diffuse="textures/actors/character/female/femalebody_1.dds")).pieces
    assert piece.skin and piece.stand


def test_hashes_tell_retexture_refit_and_order():
    files = world()
    other = box((-3, 6, 60), (3, 7, 70))
    of = lambda *a, **k: hashes(Fitting(files).dress(armor(files, *a, **k)).pieces)
    plain = of(parts=[("A", *PLATE), ("B", *other)])
    assert plain == of(parts=[("B", *other), ("A", *PLATE)])
    turned = PLATE[1][::-1][:, [1, 2, 0]]                                  # other order, other first corner
    assert plain == of(parts=[("A", PLATE[0], turned), ("B", *other)])
    red = of(diffuse="textures/blue.dds", parts=[("A", *PLATE), ("B", *other)])
    assert red[:2] == plain[:2] and red[2] != plain[2]
    wide = of(parts=[("A", PLATE[0] * [1.2, 1, 1], PLATE[1]), ("B", *other)])
    assert wide[0] != plain[0] and wide[1:] == plain[1:]


def test_a_texture_set_reaches_its_shape_only():
    files = world()
    armor(files, parts=[("A", *PLATE), ("B", *box((0, 0, 0), (1, 1, 1)))])
    swap = Swap("B", 0, ("textures/blue.dds", *[None] * 7))
    a, b = Fitting(files).dress(look("meshes/a.nif", swaps=[swap])).pieces
    assert (a.material.textures[0], b.material.textures[0]) == ("textures/red.dds", "textures/blue.dds")


def test_the_mannequin_is_a_dummy():
    """A bump on the chest goes, the figure and the arms stay."""
    turn, high = np.meshgrid(np.linspace(0, 2 * np.pi, 97)[:-1], np.linspace(60, 110, 101))
    verts = np.stack([10 * np.sin(turn), 10 * np.cos(turn), high], -1).reshape(-1, 3).astype("f4")
    normals = (verts * [1, 1, 0] / 10).astype("f4")
    bump = np.exp(-((verts - [0, 10, 95]) ** 2).sum(1) / 0.8)
    grid = np.arange(100 * 96).reshape(100, 96)
    a, b = grid, grid // 96 * 96 + (grid + 1) % 96
    tris = np.concatenate([np.stack([a, b, a + 96], -1).reshape(-1, 3), np.stack([b, b + 96, a + 96], -1).reshape(-1, 3)])
    regions = np.full(len(verts), REGIONS.index("chest"))
    (shown, _), = dummy([(verts + normals * bump[:, None], normals, tris, regions)])
    reach = np.linalg.norm(shown[:, :2], axis=1)
    assert bump.max() > 0.9 and reach.max() < 10.1 and reach.min() > 9.4
    arm = np.full(len(verts), REGIONS.index("forearm"))
    (kept, _), = dummy([(verts, normals, tris, arm)])
    np.testing.assert_array_equal(kept, verts)


def test_dds():
    picture = dds.read(texture(1, 2, 3, 4))
    assert (picture.width, picture.height, picture.format, picture.faces) == (4, 4, "rgba", [[bytes((1, 2, 3, 4)) * 16]])
    for bad in (b"no", b"DDS " + bytes(200)):
        with pytest.raises(ValueError):
            dds.read(bad)
