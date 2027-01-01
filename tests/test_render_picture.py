"""Pictures and measurements; skipped on a machine without a graphics card."""
from dataclasses import replace

import numpy as np
import pytest
from nifs import OWN_EMIT, Nif, box, world
from test_render import OVER, armor, look


@pytest.fixture(scope="module")
def card():
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as error:
        pytest.skip(f"no graphics card: {error}")
    yield context
    context.release()


@pytest.fixture
def drawing(card):
    from armor_render.draw import Renderer
    files = world()
    return files, Renderer(files, texture_mb=8, context=card)


def middle(picture):
    """The mean colour in the middle of the front view."""
    w, h = picture.width // 4, picture.height // 2
    return np.asarray(picture)[h - 5:h + 5, w - 5:w + 5].reshape(-1, 3).mean(0)


def shirt(files, path="meshes/shirt.nif", **more):
    return armor(files, path, [("Shirt", *box((-11, -6, 40), (11, 6, 121)))], slots=OVER, **more)


def test_a_red_shirt_is_red_on_a_grey_stand(drawing):
    files, renderer = drawing
    picture = renderer.picture(shirt(files), 400, 300)
    red, green, blue = middle(picture)
    assert picture.size == (400, 300) and red > 2 * green and red > 2 * blue and not picture.info["lost"]
    stand = renderer.picture(armor(files, parts=[("Belt", *box((-11, -6, 40), (11, 6, 42)))], slots=OVER), 400, 300)
    pixels = np.asarray(stand).reshape(-1, 3).astype(int)
    neutral = pixels[np.ptp(pixels, 1) <= 1]                                # the background is a little blue
    assert len(neutral) > 5000 and neutral.max() > 150


def test_a_lost_texture_is_named_and_the_piece_drawn(drawing):
    files, renderer = drawing
    picture = renderer.picture(shirt(files, diffuse="textures/gone.dds"), 200, 150)
    assert picture.info["lost"] == ["textures/gone.dds"]


def test_what_glows_is_brighter(drawing):
    files, renderer = drawing
    plain, glowing = (middle(renderer.picture(shirt(files, f"meshes/{n}.nif", diffuse="textures/blue.dds", **more), 200, 150)).sum()
                      for n, more in enumerate(({}, {"flags1": OWN_EMIT, "emit": (1, 1, 1)})))
    assert glowing > plain + 20


def test_covered_is_what_the_piece_hides(drawing):
    files, renderer = drawing
    assert renderer.measure(shirt(files)).covered["chest"] == pytest.approx(1, abs=0.02)
    front = renderer.measure(armor(files, parts=[("Plate", *box((-12, 6, 80), (12, 7, 121)))], slots=OVER))
    assert front.covered["chest"] == pytest.approx(0.5, abs=0.03) and front.covered["pelvis"] < 0.05
    half = renderer.measure(armor(files, "meshes/half.nif", [("Plate", *box((-12, 6, 80), (0, 7, 121)))], slots=OVER))
    assert half.covered["chest"] == pytest.approx(0.25, abs=0.03)
    assert half.exposure > front.exposure


def test_holes_in_the_texture_cover_nothing(drawing):
    files, renderer = drawing
    nif = Nif()
    shape = nif.shape("Net", *box((-12, 6, 80), (12, 7, 121)), nif.material("textures/clear.dds"), nif.cutout())
    files["meshes/net.nif"] = nif.bytes(nif.node("Root", [shape]))
    assert renderer.measure(look("meshes/net.nif", slots=OVER)).covered["chest"] == 0


def test_many_keeps_the_order_and_goes_on_after_a_bad_one(drawing):
    files, renderer = drawing
    looks = [shirt(files, f"meshes/{i}.nif", diffuse=f"textures/{'red' if i % 2 else 'blue'}.dds") for i in range(9)]
    looks.insert(4, look("meshes/none.nif"))
    first, again = (list(renderer.many(looks, 200, 150)) for _ in range(2))
    assert [r.look for r in first] == looks and [bool(r.error) for r in first] == [i == 4 for i in range(10)]
    for look_, a, b in zip(looks, first, again):
        assert a.measurement == b.measurement
        if not a.error:
            assert a.picture.tobytes() == b.picture.tobytes() == renderer.picture(look_, 200, 150).tobytes()
            assert a.measurement.colors and replace(a.measurement, colors=[]) == renderer.measure(look_)


def test_the_texture_cache_keeps_its_limit(drawing):
    from nifs import dds
    files, renderer = drawing
    renderer.textures.limit = 3 * 64 * 64 * 4
    for i in range(8):
        files[f"textures/{i}.dds"] = dds(i, i, i, 255, size=64)
        renderer.picture(shirt(files, f"meshes/{i}.nif", diffuse=f"textures/{i}.dds"), 100, 75)
        assert renderer.textures.size <= renderer.textures.limit


def test_packed_textures_look_the_same_when_unpacked_here(card):
    """For cards that do not know a format."""
    from armor_render import dds
    from armor_render.draw import Textures, unknown_formats
    assert dds.BC7 not in unknown_formats(card) or card.version_code < 420
    block = bytes([200, 20, 1, 2, 3, 4, 5, 6, 0x12, 0xF3, 0x10, 0x11, 1, 2, 3, 4])           # the colours in the order all decoders agree on
    for form, size in ((dds.DXT1, 8), (dds.DXT5, 16), (dds.BC5, 16), (dds.BC7, 16)):
        packed = dds.Picture(8, 4, form, [[(block if size == 16 else block[8:]) * 2]])
        plain = dds.unpacked(packed)
        assert isinstance(plain.format, str) and len(plain.faces[0][0]) == 32 * dds.BYTES[plain.format]
        if form not in unknown_formats(card):
            from OpenGL import GL
            number = Textures._upload(packed)
            GL.glBindTexture(GL.GL_TEXTURE_2D, number)
            seen = np.frombuffer(GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE), "u1").reshape(-1, 4).astype(int)
            channels = dds.BYTES[plain.format] if form != dds.BC5 else 2
            own = np.frombuffer(plain.faces[0][0], "u1").reshape(-1, dds.BYTES[plain.format]).astype(int)
            assert abs(seen[:, :channels] - own[:, :channels]).max() <= 8, form
            GL.glDeleteTextures(1, [number])
