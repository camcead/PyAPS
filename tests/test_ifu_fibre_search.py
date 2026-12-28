import numpy as np
from astropy.io import fits

from PyAPS import aps_ifu_fibre_search as F
from PyAPS import aps_ifu_seg3d_verify as V


def _field(tmp_path, sign=1.0, seed=3):
    """A 20" square field: three dithered exposures of a hex-like fibre grid, one point source with one line."""
    header = fits.Header({"NAXIS": 2, "NAXIS1": 40, "NAXIS2": 40, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
                          "CRPIX1": 20.5, "CRPIX2": 20.5, "CRVAL1": 150.0, "CRVAL2": 0.0,
                          "CD1_1": -0.5 / 3600, "CD2_2": 0.5 / 3600})
    path = str(tmp_path / "cube.fit")
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((40, 40), np.float32), header)]).writeto(path)
    rng = np.random.default_rng(seed)
    model = V.SourceModel()
    wave = 5000.0 + 0.5 * np.arange(400)
    line = np.exp(-4 * np.log(2) * ((wave - 5100.0) / 3.0) ** 2)
    exposures = []
    for dx, dy in ((0.0, 0.0), (1.1, 0.4), (-0.6, -1.0)):
        x, y = np.meshgrid(np.arange(-9, 9.1, 2.4), np.arange(-9, 9.1, 2.4))
        x, y = x.ravel() + dx, y.ravel() + dy
        fraction = np.interp(np.hypot(x, y), model.distance, model.fraction(0.45, model.distance))
        data = rng.normal(0, 1, (len(x), len(wave))) + sign * 60 * fraction[:, None] * line[None, :]
        exposures.append(dict(wave=wave, step=0.5, ra=150.0 + x / 3600, dec=y / 3600, use=np.ones(len(x), bool),
                              d=data.astype(np.float32), iv=np.ones_like(data, np.float32)))
    return path, exposures, model, wave


def test_a_point_source_line_is_found_at_its_place_from_the_fibres_of_all_exposures(tmp_path):
    path, exposures, model, wave = _field(tmp_path)
    grid = F.Grid(path, exposures, model, seeing=1.0)
    parts = [F.weighted(V.filtered(e, 3.0)) for e in exposures]
    snr = F.search_cube(grid, parts)
    k, iy, ix = np.unravel_index(np.argmax(snr), snr.shape)
    position = iy * grid.shape[1] + ix
    assert abs(wave[k] - 5100.0) <= 1.0
    assert np.hypot((grid.ra[position] - 150.0) * 3600, grid.dec[position] * 3600) <= 1.0
    per_exposure = F.exposure_snr(grid, parts, position, k)
    assert len(per_exposure) == 3 and min(per_exposure) > 3
    np.testing.assert_allclose(snr[k, iy, ix] ** 2, np.sum(np.square(per_exposure)), rtol=0.25)


def test_the_sign_flipped_search_is_the_search_of_the_flipped_data(tmp_path):
    path, exposures, model, _ = _field(tmp_path)
    grid = F.Grid(path, exposures, model, seeing=1.0)
    snr = F.search_cube(grid, [F.weighted(V.filtered(e, 3.0)) for e in exposures])
    flipped = [dict(e, d=-e["d"]) for e in exposures]
    other = F.search_cube(grid, [F.weighted(V.filtered(e, 3.0)) for e in flipped])
    np.testing.assert_allclose(other, -snr, atol=1e-4)


def test_continuum_removal_leaves_a_line_and_takes_off_a_slope():
    wave = np.arange(600)
    data = (100 + 0.1 * wave + 50 * np.exp(-0.5 * ((wave - 300) / 3.0) ** 2))[None, :].astype(np.float32)
    out = F.remove_continuum(data, np.ones_like(data), 40)
    assert abs(out[0, 300] - 50) < 5 and np.abs(out[0, 100:200]).max() < 3


def test_parents_are_read_at_the_position_of_each_candidate(tmp_path):
    from astropy.table import Table
    path, *_ = _field(tmp_path)
    image = np.zeros((40, 40), np.int32)
    image[18:22, 18:22] = 7
    header = fits.getheader(path, 1)
    parents = str(tmp_path / "parents.fits")
    fits.HDUList([fits.PrimaryHDU(image, header)]).writeto(parents)
    table = Table(dict(RA=[150.0, 150.0 + 8 / 3600, 151.0], DEC=[0.0, 0.0, 0.0], on_parent=[-1, -1, -1]))
    F.mark_parents(table, parents)
    assert list(table["on_parent"]) == [7, 0, 0]
