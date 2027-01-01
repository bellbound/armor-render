"""Hair and cloth with SMP physics: reading the settings and where a chain comes to rest."""
from types import SimpleNamespace as Some

import numpy as np

from armor_render import physics

XML = b"""<system xmlns="FSMP-Validator"><bone name="Head"/>
<bone-default><mass>1</mass></bone-default><bone name="A"/><bone name="B"/><bone name="Lost"/>
<generic-constraint-default><linearLowerLimit x="0" y="0" z="0"/><linearUpperLimit x="0" y="0" z="0"/>
<angularLowerLimit x="-%(a)s" y="-%(a)s" z="-%(a)s"/><angularUpperLimit x="%(a)s" y="%(a)s" z="%(a)s"/></generic-constraint-default>
<constraint-group><generic-constraint bodyA="A" bodyB="Head"/><generic-constraint bodyA="B" bodyB="A"/></constraint-group></system>"""


def at(*place):
    out = np.eye(4)
    out[:3, 3] = place
    return out


def chain(angle: str):
    """Two bones that stick out sideways from a head 100 above the ground."""
    nodes = {"head": at(0, 0, 100), "a": at(10, 0, 100), "b": at(20, 0, 100), "lost": at(0, 0, 50)}
    nif = Some(link="Data\\Meshes\\x.xml", nodes={i: Some(name=n, parent=i - 1) for i, n in enumerate(("head", "a", "b"))})
    files = Some(read=lambda name: XML % {b"a": angle.encode()} if name == "meshes/x.xml" else None)
    skeleton = Some(get=lambda name: nodes["head"] if name.lower() == "head" else None)
    rig = physics.rig(nif, files, skeleton, nodes, lambda name: "head")
    far = physics.Skin(np.array([[0, 500.0, 0]]), np.array([[0, 1.0, 0]]))
    ways = physics.settle(rig, [({}, far)], [])
    return rig, [(ways[n] @ nodes[n])[:3, 3] for n in ("a", "b")]


def test_free_chain_hangs_down():
    rig, (a, b) = chain("3")
    assert rig.bones == ["a", "b", "head"]                       # nothing holds "lost": it stays where it is
    assert a[2] < 92 and b[2] < 82
    assert abs(np.linalg.norm(a - [0, 0, 100]) - 10) < 0.3 and abs(np.linalg.norm(b - a) - 10) < 0.3


def test_limits_hold_it():
    _, (a, b) = chain("0.1")
    assert 98 < a[2] < 99.5 and 95.5 < b[2] < 98


def test_no_xml_no_physics():
    assert physics.rig(Some(link="gone.xml", nodes={}), Some(read=lambda name: None), Some(get=lambda n: None), {}, None) is None
