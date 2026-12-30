"""The explorer's own copy of the sky image: who gets it, what of the disk can be reached, and that a page opened from weaveOR loads
nothing from elsewhere."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_TOOL = Path(__file__).parents[1] / "tools" / "mirror_sky.py"


@pytest.fixture
def explorer(monkeypatch, tmp_path):
    from PyAPS import aps_explorer as ex

    folder = tmp_path / "sky"
    (folder / "Norder3/Dir0").mkdir(parents=True)
    (folder / "Norder3/Dir0/Npix12.jpg").write_bytes(b"\xff\xd8tile\xff\xd9")
    (folder / "properties").write_text("hips_order = 3\n")
    (folder / "LICENCE.txt").write_text("text")
    (tmp_path / "secret.jpg").write_text("secret")
    monkeypatch.setattr(ex.SKY, "folder", folder)
    return ex


_TILE = "/_sky/Norder3/Dir0/Npix12.jpg"


def test_the_copy_is_served(explorer):
    client = explorer.app.server.test_client()
    tile, text = client.get(_TILE), client.get("/_sky/properties")
    assert tile.data.startswith(b"\xff\xd8") and tile.mimetype == "image/jpeg"
    assert "private" in tile.headers["Cache-Control"] and "public" not in tile.headers["Cache-Control"]
    assert b"hips_order" in text.data and "no-store" in text.headers["Cache-Control"]
    assert explorer.SKY.url == "/_sky"


@pytest.mark.parametrize("name", [
    "LICENCE.txt", "../secret.jpg", "..%2Fsecret.jpg", "Norder3/Dir0/../../../secret.jpg", "Norder3/Dir0/Npix12.jpg%00", "Norder3",
    "Norder3/Dir0/Npix13.jpg", "Norder3/Dir0/Npix12.jpg/", "Norder3/Dir0/Npix12.png", "Norder03x/Dir0/Npix12.jpg", "//etc/passwd",
    "Norder3/Dir0/Npix12.jpg%0a", "Norder%D9%A3/Dir0/Npix12.jpg"])
def test_nothing_else_is_served(explorer, name):
    answer = explorer.app.server.test_client().get("/_sky/" + name)
    assert answer.status_code in (301, 308, 404) and b"secret" not in answer.data


def test_a_link_out_of_the_folder_is_not_followed(explorer, tmp_path):
    (explorer.SKY.folder / "Norder3/Dir0/Npix14.jpg").symlink_to(tmp_path / "secret.jpg")
    (explorer.SKY.folder / "Norder4").symlink_to(tmp_path)
    (tmp_path / "Dir0").mkdir()
    (tmp_path / "Dir0/Npix1.jpg").write_text("secret")
    client = explorer.app.server.test_client()
    for name in ("Norder3/Dir0/Npix14.jpg", "Norder4/Dir0/Npix1.jpg"):
        assert client.get("/_sky/" + name).status_code == 404


def test_without_a_copy(explorer, monkeypatch):
    monkeypatch.setattr(explorer.SKY, "folder", None)
    assert explorer.SKY.url is None
    assert explorer.app.server.test_client().get(_TILE).status_code == 404


def test_only_a_browser_with_a_dataset_gets_it(explorer, monkeypatch):
    ex = explorer
    monkeypatch.setattr(ex._auth, "REQUIRE_WEAVEOR_AUTH", True)
    monkeypatch.setattr(ex._sess, "MULTI_SESSION", True)
    signed_in, empty = ex._sess.SessionBundle(), ex._sess.SessionBundle()
    signed_in.slots[ex._auth._AUTH_SLOT] = {"user": "u"}
    monkeypatch.setattr(ex._sess, "_sessions", {"abc/tab1": signed_in, "def": empty})

    def status(cookie):
        client = ex.app.server.test_client()
        if cookie is not None:
            client.set_cookie(ex._sess.SESSION_COOKIE_NAME, cookie)
        return [client.get(p).status_code for p in (_TILE, "/_sky/properties", "/_sky/Norder3/Dir0/Npix13.jpg")]

    assert status("abc") == [200, 200, 404]
    for stranger in (None, "", "def", "ab", "abc/tab1x", "None"):
        assert status(stranger) == [403] * 3
    assert len(ex._sess._sessions) == 2  # tiles open no sessions


def test_a_page_from_weaveor_loads_only_from_here(explorer, monkeypatch):
    ex = explorer
    client = ex.app.server.test_client()
    assert "Content-Security-Policy" not in client.get("/").headers  # at home the outside sky servers may be used
    monkeypatch.setattr(ex._auth, "REQUIRE_WEAVEOR_AUTH", True)
    policy = client.get("/?token=x").headers["Content-Security-Policy"]
    assert policy == ex._web._ONLY_HERE and "http" not in policy and "*" not in policy
    assert client.get("/").headers["Content-Security-Policy"] == policy  # also the page that sends people back to weaveOR


@pytest.mark.parametrize("auth, outside", [(False, "yes"), (True, "no")])
def test_the_map_knows_where_it_may_look(explorer, monkeypatch, auth, outside):
    monkeypatch.setattr(explorer._auth, "REQUIRE_WEAVEOR_AUTH", auth)
    monkeypatch.setattr(explorer._auth, "current_auth", lambda b: {"user": "u"})
    client = explorer.app.server.test_client()
    text = client.get("/_dash-layout").get_data(as_text=True).replace("\\u002f", "/")
    assert f'"data-outside":"{outside}"' in text and '"data-sky":"/_sky"' in text


def _mirror():
    spec = importlib.util.spec_from_file_location("mirror_sky", _TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tiles_of_the_copy():
    mirror = _mirror()
    np.testing.assert_allclose(mirror.centre_dec(0, range(12)), [41.8103] * 4 + [0] * 4 + [-41.8103] * 4, atol=1e-3)
    np.testing.assert_allclose(mirror.centre_dec(1, [0, 1, 2, 3, 16, 32, 35]), [19.4712, 41.8103, 41.8103, 66.4435, -19.4712, -66.4435, -19.4712],
                               atol=1e-3)
    north = mirror.tiles_of(6, -40)
    assert len(north) / (12 * 4 ** 6) == pytest.approx((1 + np.sin(np.radians(41))) / 2, abs=0.01)
    assert mirror.tile_path(9, 3145727) == "Norder9/Dir3140000/Npix3145727.jpg"


def test_properties_of_the_copy(tmp_path):
    mirror = _mirror()
    mirror.write_properties(tmp_path, "hips_order = 9\nhips_status = public master clonableOnce\nhips_service_url = https://x\n"
                                      "hips_frame = equatorial\n", 5)
    text = (tmp_path / "properties").read_text()
    assert "hips_order = 5" in text and "private mirror unclonable" in text and "service_url" not in text and "equatorial" in text


def test_the_check_of_the_copy(tmp_path, capsys):
    mirror = _mirror()
    names = [tmp_path / mirror.tile_path(0, t) for t in range(12)]
    names[0].parent.mkdir(parents=True)
    for path in names:
        path.write_bytes(b"\xff\xd8tile\xff\xd9")
    assert mirror.check(tmp_path, 0, -90, 2) == 0
    names[3].write_bytes(b"\xff\xd8ti")
    names[4].write_bytes(b"")
    names[5].unlink()
    assert mirror.check(tmp_path, 0, -90, 2) == 3 and not names[3].exists() and not names[4].exists()
