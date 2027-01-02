"""Poses: which files a name means, and the body and its clothes bending along with the bones."""
from types import SimpleNamespace as Some

import numpy as np
import pytest
from nifs import Files, world
from test_render import OVER, armor, box

from armor_render import mesh, pose
from armor_render.mesh import Fitting
from armor_render.pose import Pose, PoseError, find, posed

LEFT = pose._matrix((0, 0, 90), (0, np.sqrt(.5), 0, np.sqrt(.5)), (1, 1, 1))      # the chest, turned a quarter to the side


@pytest.fixture
def pack(tmp_path):
    (tmp_path / "Fox").mkdir()
    for name in ("A1", "A2", "A10", "B1", "C[1]", "FNIS_Fox_Behavior"):
        (tmp_path / "Fox" / f"{name}.hkx").write_bytes(b"x")
    return tmp_path


def test_names_folders_and_moments(pack):
    names = lambda text: [p.name for p in find(text, pack)]
    assert names("Fox") == names(str(pack / "Fox")) == ["A1", "A2", "A10", "B1", "C[1]"]
    assert names("Fox/A*") == ["A1", "A2", "A10"] and names("A2@1.5") == ["A2@1.5"] and names("Fox/C[1]") == ["C[1]"]
    assert find("Fox/A2@1.5", pack)[0].at == 1.5
    for wrong in ("Fox/C1", "../Fox/A1"):
        with pytest.raises(PoseError):
            find(wrong, pack)
    with pytest.raises(PoseError, match="no pose file"):
        find("Fox/A1")


def test_a_broken_file_says_so(pack):
    with pytest.raises(PoseError, match="A1"):
        pose.bones(find("Fox/A1", pack)[0], {})


@pytest.mark.parametrize("numbers", [[], [1, 0, 7]])
def test_tracks_beyond_the_skeleton_are_ignored(monkeypatch, numbers):
    """Three tracks without names for a skeleton of two bones."""
    tracks = [Some(translations=[(i, 0, 0)], rotations=[(0, 0, 0, 1)], scales=[(1, 1, 1)]) for i in range(3)]
    monkeypatch.setattr(pose, "animation", lambda path: Some(bone_names=[], track_to_bone_indices=numbers, num_tracks=3, num_frames=1, duration=0, tracks=tracks))
    monkeypatch.setattr(pose.hkx, "_parse_skeleton_hkx", lambda data: Some(bones=["Hip", "Chest"] if data else []))
    found = pose.bones(Pose("x.hkx"), Files({pose.ORDER: b"skeleton"}))
    assert {name: at[0, 3] for name, at in found.items()} == ({"chest": 0, "hip": 1} if numbers else {"hip": 0, "chest": 1})
    with pytest.raises(PoseError, match="no skeleton"):
        pose.bones(Pose("x.hkx"), Files())


def test_body_and_clothes_bend_with_the_bones(monkeypatch):
    monkeypatch.setattr(mesh, "bones", lambda *_: {"npc spine2 [spn2]": LEFT})
    files = world()
    look = armor(files, parts=[("Hat", *box((-2, -2, 118), (2, 2, 122)))], slots=OVER)
    fitting = Fitting(files)
    still = fitting.dress(look)
    bent = fitting.pose(fitting.dress(posed(look, Pose("x"))))
    body, before = bent.body[0].verts, still.body[0].verts
    chest = before[:, 2] > 80
    np.testing.assert_allclose(body[~chest], before[~chest], atol=1e-3)
    np.testing.assert_allclose(body[chest][:, 0], before[chest][:, 2] - 90, atol=1e-3)          # what was above now lies beside
    np.testing.assert_allclose(np.linalg.norm(bent.body[0].normals, axis=1), 1, atol=1e-3)
    assert fitting.pose(still) is still


def test_only_an_even_size_counts():
    size = lambda *scale: np.linalg.norm(pose._matrix((0, 0, 0), (0, 0, 0, 1), scale)[:3, :3], axis=0)
    np.testing.assert_allclose(size(.9, .9, .9), .9)
    np.testing.assert_allclose(size(1.95, 1, 1), 1)
