"""Patch areas grown from the data (aps_ifu_region), and their rows in the patch map."""
import numpy as np
import pytest
from astropy.io import fits
from test_cube_corrections import write_cube
from test_ifu_patchmap import ids, patch_table

from PyAPS import aps_ifu_patchmap as pm
from PyAPS import aps_ifu_region as region

PIX = 0.5


def noise_images(shape=(160, 180), sigma=1.0, n=3, seed=1):
    rng = np.random.default_rng(seed)
    return [rng.normal(0.0, sigma, shape) for _ in range(n)]


def blob(shape, x, y, sigma_pix, peak):
    yy, xx = np.indices(shape)
    return peak * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / sigma_pix ** 2)


def detection(image, level):
    """segmentation map and objects of the pixels above `level`, as sep gives them"""
    from scipy import ndimage

    segmap, n = ndimage.label(image > level)
    objects = []
    for label in range(1, n + 1):
        ys, xs = np.nonzero(segmap == label)
        w = image[ys, xs]
        x, y = np.average(xs, weights=w), np.average(ys, weights=w)
        objects.append(dict(x=x, y=y, a=np.sqrt(np.average((xs - x) ** 2, weights=w)),
                            b=np.sqrt(np.average((ys - y) ** 2, weights=w))))
    return segmap, objects


def test_noise_of_a_pixel_set_counts_correlation():
    noise = region.AreaNoise(noise_images())
    mask = np.zeros((160, 180), bool)
    mask[50:60, 50:60] = True
    assert noise.random(mask) == pytest.approx(0.1, rel=0.15)
    from scipy import ndimage

    correlated = [ndimage.uniform_filter(i, 5) for i in noise_images()]
    assert region.AreaNoise(correlated).random(mask) > 2.5 * region.AreaNoise([c * 0 + i for c, i in zip(
        correlated, noise_images(sigma=correlated[0].std(), seed=2))]).random(mask)
    assert region.AreaNoise(noise_images(), zero=0.2).mean(mask) == pytest.approx(np.hypot(0.1, 0.2), rel=0.1)
    assert region.AreaNoise(sigma_pix=2.0, eta=lambda n: 3.0).random(mask) == pytest.approx(3.0 * 2.0 / 10)


def test_one_exposure_keeps_the_error_of_the_sky_level(monkeypatch):
    from PyAPS import aps_cube_corrections, aps_ifu_collapse, aps_ifu_noise

    rng = np.random.default_rng(3)
    values = np.concatenate([np.zeros(100), rng.normal(0.0, 2.0, 64)])
    use = np.array(["T"] * 100 + ["S"] * 64)
    monkeypatch.setattr(aps_ifu_noise, "exposure_groups", lambda files: [["single_1.fit"]])
    monkeypatch.setattr(aps_ifu_collapse, "load_arms",
                        lambda files, **kw: (None, None, (np.zeros(164), np.zeros(164), use)))
    monkeypatch.setattr(aps_ifu_collapse, "collapse_spectra", lambda arms: type("W", (), dict(image=values))())
    monkeypatch.setattr(aps_cube_corrections, "eta_by_size", lambda path, ids: lambda n: 1.0)
    noise = region.field_noise(["stackcube_1.fit"], np.ones((20, 20)), None, None, PIX, 1.0)
    sky = values[100:]
    expected = 1.4826 * np.median(np.abs(sky - np.median(sky))) / 8.0
    assert noise.zero == pytest.approx(expected) and noise.zero > 0.1
    mask = np.ones((20, 20), bool)
    assert noise.mean(mask) == pytest.approx(np.hypot(1.0 / 20, expected))


def test_the_scale_of_the_noise_images_leaves_the_sky_level_error_alone(monkeypatch):
    from PyAPS import aps_ifu_collapse, aps_ifu_noise

    rng = np.random.default_rng(4)
    values = np.concatenate([np.zeros(100), rng.normal(0.0, 2.0, 64)])
    use = np.array(["T"] * 100 + ["S"] * 64)
    monkeypatch.setattr(aps_ifu_noise, "exposure_groups", lambda files: [["single_1.fit"], ["single_2.fit"]])
    monkeypatch.setattr(aps_ifu_collapse, "load_arms",
                        lambda files, **kw: (None, None, (np.zeros(164), np.zeros(164), use)))
    monkeypatch.setattr(aps_ifu_collapse, "collapse_spectra", lambda arms: type("W", (), dict(image=values))())
    monkeypatch.setattr(aps_ifu_noise, "signed_images", lambda *a: noise_images((20, 20), n=1))
    monkeypatch.setattr(aps_ifu_noise, "scale_to", lambda images, *a: [3.0 * i for i in images])
    noise = region.field_noise(["stackcube_1.fit"], np.ones((20, 20)), None, None, PIX, 1.0)
    sky = values[100:]
    one = 1.4826 * np.median(np.abs(sky - np.median(sky))) / 8.0
    assert noise.zero == pytest.approx(one / np.sqrt(2)) and len(noise.images) == 1


def test_watershed_divides_two_sources():
    image = blob((60, 90), 30, 30, 8, 10) + blob((60, 90), 60, 30, 8, 10)
    segmap = np.where(blob((60, 90), 30, 30, 3, 1) > 0.5, 1, 0) + np.where(blob((60, 90), 60, 30, 3, 1) > 0.5, 2, 0)
    owner = region.basins(image, segmap, np.ones(image.shape, bool))
    assert np.all(owner[:, :44] == 1) and np.all(owner[:, 47:] == 2)


def test_a_galaxy_grows_as_far_as_it_shows_light_and_not_into_its_neighbour():
    shape = (160, 180)
    galaxy = blob(shape, 70, 80, 14, 8.0)
    star = blob(shape, 115, 80, 3, 30.0)
    image = galaxy + star + noise_images(shape, n=1, seed=5)[0]
    image[:, :5] = np.nan
    segmap, objects = detection(galaxy + star, 3.0)
    masked = np.zeros(shape, bool)
    masked[40:55, 60:80] = True
    areas = region.grow_regions(np.where(np.isfinite(image), image, np.nan), segmap, objects,
                                region.AreaNoise(noise_images(shape)), PIX, 2.6, masked=masked)
    large, point = sorted(areas, key=lambda a: -a["region"].sum())
    assert large["rule"] == "resolved" and point["rule"] == "compact"
    reach = np.sqrt(large["region"].sum() / np.pi)
    assert 14 * np.sqrt(2 * np.log(8.0 / 0.6)) < reach < 14 * 3.5 and not large["field_end"]
    assert not (large["region"] & point["region"]).any()
    assert not (large["region"] & (masked | ~np.isfinite(image))).any()
    assert 0.3 < point["psf_fraction"] <= 1.0 and np.isnan(large["psf_fraction"])
    element = np.pi * (0.5 * 2.6 / PIX) ** 2
    assert round(element) <= point["region"].sum() < np.pi * (1.2 * 2.6 / PIX) ** 2


def test_a_source_larger_than_the_field_is_a_lower_limit():
    shape = (100, 100)
    galaxy = blob(shape, 50, 50, 60, 20.0)
    segmap, objects = detection(galaxy, 14.0)
    area = region.grow_regions(galaxy, segmap, objects, region.AreaNoise(noise_images(shape)), PIX, 2.6)[0]
    assert area["field_end"] and area["region"].sum() > 0.95 * galaxy.size


def test_gaps_between_fibres_do_not_stop_growth_or_look_like_the_field_edge():
    shape = (140, 140)
    yy, xx = np.indices(shape)
    lattice = ((xx % 8) < 5) & ((yy % 8) < 5)                   # fibre footprints with 3-pixel gaps
    galaxy = blob(shape, 70, 70, 10, 8.0)
    image = np.where(lattice, galaxy + noise_images(shape, n=1, seed=7)[0], np.nan)
    segmap = np.where((galaxy > 3.0) & lattice, 1, 0)
    obj = [dict(x=70.0, y=70.0, a=8.0, b=8.0)]
    noise = [np.where(lattice, n, np.nan) for n in noise_images(shape)]
    area = region.grow_regions(image, segmap, obj, region.AreaNoise(noise), PIX, 2.6)[0]
    assert not area["field_end"] and not (area["region"] & ~lattice).any()
    reach = np.sqrt(area["region"].sum() / lattice.mean() / np.pi)
    assert 10 * np.sqrt(2 * np.log(8.0 / 0.8)) < reach < 10 * 3.5


def test_ellipse_with_the_moments_of_the_region():
    yy, xx = np.mgrid[:101, :101]
    t = np.radians(30.0)
    along = (xx - 50) * np.cos(t) + (yy - 50) * np.sin(t)
    across = -(xx - 50) * np.sin(t) + (yy - 50) * np.cos(t)
    a, b, angle = region.moments_ellipse((along / 30) ** 2 + (across / 12) ** 2 <= 1, 50, 50, PIX)
    assert (a, b, angle) == (pytest.approx(30.0, rel=0.02), pytest.approx(12.0, rel=0.02), pytest.approx(30, abs=1))


def test_a_grown_row_takes_its_area_without_a_size_factor(tmp_path):
    cube = write_cube(tmp_path / "stackcube_1.fit")
    path = tmp_path / "x_targets_mod.fits"
    table = patch_table([("T", 0, 0, 4, 4, 0, "GALAXY")])       # one target, no field row: ExGal would take 3 x
    table.write(path)
    spaxels = np.arange(100, 140)
    grown = [dict(aperture=pm.aperture_of(table[0]), spaxels=spaxels, rule="resolved", field_end=True,
                  excluded_share=0.25, level=2.0, psf_fraction=0.7)]
    pm.write_for_tables(cube, tmp_path, "x", path, grown=grown)
    patch_map = pm.PatchRegions(path)
    for factor in (3.0, 0.5, 1.0):
        aps_ids, aperture, is_grown = patch_map.for_row(table[0], pm.aperture_of(table[0], factor))
        assert is_grown and aperture == pm.aperture_of(table[0]) and np.array_equal(aps_ids, spaxels + 1)
    assert len(patch_map.apertures) == 1
    rows = fits.getdata(tmp_path / "x_patchmap.fits", "REGIONS")
    assert rows["GROWN"][0] and rows["FIELD_END"][0] and rows["EXCLUDED"][0] == 0.25 and rows["PSF_FRAC"][0] == 0.7
    pm.write_for_tables(cube, tmp_path, "x", path)
    aps_ids, aperture, is_grown = pm.PatchRegions(path).for_row(table[0], pm.aperture_of(table[0], 3.0))
    assert not is_grown and aperture == pm.aperture_of(table[0], 3.0)
    assert np.array_equal(aps_ids, ids(cube, area=aperture))
