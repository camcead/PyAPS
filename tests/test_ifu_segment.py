"""Patch areas from the segments of a gap-aware detection (aps_ifu_segment)."""
import numpy as np
import pytest
from astropy.io import fits
from test_cube_corrections import write_cube
from test_ifu_patchmap import ids, patch_table

from PyAPS import aps_ifu_patchmap as pm
from PyAPS import aps_ifu_segment as seg


def single_file(path, east_arcsec=0.0, north_arcsec=0.0, n=20):
    """a single exposure with a FIBTABLE: TARG = FIBRE + the offset"""
    ra = 150.0 + np.arange(n) * 2.0 / 3600.0
    dec = np.full(n, 30.0)
    use = np.array(["T"] * (n - 4) + ["S"] * 4)
    columns = [fits.Column(name="Nspec", format="J", array=np.arange(n) + 1),
               fits.Column(name="FIBRERA", format="D", array=ra), fits.Column(name="FIBREDEC", format="D", array=dec),
               fits.Column(name="TARGRA", format="D", array=ra + east_arcsec / 3600.0 / np.cos(np.radians(30.0))),
               fits.Column(name="TARGDEC", format="D", array=dec + north_arcsec / 3600.0),
               fits.Column(name="TARGUSE", format="1A", array=use),
               fits.Column(name="STATUS", format="1A", array=np.array(["A"] * n))]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(columns, name="FIBTABLE")]).writeto(path)
    return str(path), ra, dec, fits.getdata(path, "FIBTABLE")


def bundles_on_the_slit(pattern, noise=0.002, seed=0, lit=None):
    """8 sky bundles of 7 fibres at scattered slit places, with a residual that follows the slit"""
    rng = np.random.default_rng(seed)
    place = rng.permutation(np.arange(1, 601))[:56].astype(float)
    bundle = np.repeat(np.arange(8), 7)
    value = pattern(place) + rng.normal(0.0, noise, place.size)
    if lit is not None:
        value[bundle == lit] += 0.2
    return place, value, bundle


def wave(place):
    return 0.03 * np.sin(np.asarray(place) / 90.0) - 0.01


def test_a_residual_that_follows_the_slit_is_corrected():
    fit = seg.SlitFit(*bundles_on_the_slit(wave))
    at = np.arange(20.0, 580.0)
    assert fit.apply and not fit.lit and fit.gain > 3 * fit.gain_error
    assert np.sqrt(np.mean((fit.predict(at) - wave(at)) ** 2)) < 0.006
    assert fit.sigma < 0.008


def test_the_gate_refuses_noise_and_bundles_with_light_are_left_out():
    refused = [not seg.SlitFit(*bundles_on_the_slit(lambda p: 0.0 * p, seed=s)).apply for s in range(20)]
    assert sum(refused) >= 17
    fit = seg.SlitFit(*bundles_on_the_slit(wave, lit=3))
    assert fit.lit == [3] and fit.apply
    at = np.arange(20.0, 580.0)
    assert np.sqrt(np.mean((fit.predict(at) - wave(at)) ** 2)) < 0.007
    assert not seg.SlitFit([1.0, 2.0], [0.1, 0.1], [0, 1]).apply


def test_sky_fibres_are_grouped_into_their_bundles():
    ra = 10.0 + np.array([0, 3, 6, 100, 103, 200]) / 3600.0
    assert list(seg.sky_bundles(ra, np.zeros(6))) == [0, 0, 0, 1, 1, 2]


def test_the_residual_is_a_share_of_the_subtracted_sky():
    sky = np.linspace(50.0, 60.0, 100)
    share = np.array([0.02, -0.03, 0.0])
    data = share[:, None] * sky
    out = seg.sky_residual(data, data + sky, np.ones_like(data))
    assert np.allclose(out, share, atol=2e-3)


def test_the_correction_takes_the_share_of_the_sky_off_the_blue_arm(tmp_path, monkeypatch):
    from PyAPS import aps_ifu_collapse, aps_ifu_noise

    path, ra, dec, table = single_file(tmp_path / "single_1.fit")
    fits.setval(path, "CAMERA", value="WEAVEBLUE")
    n = ra.size
    blue = (np.linspace(4000.0, 5000.0, 50), np.ones((n, 50), np.float32), np.ones((n, 50), np.float32))
    red = (np.linspace(6000.0, 7000.0, 50), np.ones((n, 50), np.float32), np.ones((n, 50), np.float32))
    sky = np.full((n, 50), 100.0, np.float32)
    targets = (table["TARGRA"].copy(), table["TARGDEC"].copy(), table["TARGUSE"].copy())

    def load_arms(files, fibres=False, skysub=True, **flags):
        arms = [blue if skysub else (blue[0], blue[1] + sky, blue[2]), red]
        return arms, np.arange(n), targets

    class Fit:
        apply, width, gain, gain_error, lit, sigma = True, 30.0, 0.01, 0.001, [], 0.002

        def predict(self, place):
            return np.full(np.shape(place), 0.02)

    monkeypatch.setattr(aps_ifu_collapse, "load_arms", load_arms)
    monkeypatch.setattr(seg, "slit_fit", lambda p: Fit())
    r, d, delta, info = seg.exposure_correction([path])
    assert delta.size == n - 4 and np.allclose(r, ra[: n - 4])
    assert np.allclose(delta, -1.0, atol=1e-5)          # 2% of 100 off the blue arm, half of the white value
    assert info["sigma"] == pytest.approx(0.002 * 50.0, rel=1e-4) and not info["pooled"]
    monkeypatch.setattr(aps_ifu_noise, "exposure_groups", lambda files: [[path], ["missing.fit"]])
    monkeypatch.setattr(aps_ifu_noise, "grid_fibres", lambda r, d, v, header, shape: np.where(
        np.arange(shape[0] * shape[1]).reshape(shape) < 4, v.mean(), np.nan))
    correction, sigma, infos = seg.slit_correction(["stackcube_1.fit"], None, (4, 5))
    assert np.allclose(correction.ravel()[:4], -1.0, atol=1e-5) and np.all(correction.ravel()[4:] == 0)
    assert len(infos) == 1 and sigma == pytest.approx(0.1, rel=1e-4)


def lattice(shape):
    """fibre footprints with gaps, as an undithered cube"""
    yy, xx = np.indices(shape)
    return ((xx % 8) < 5) & ((yy % 8) < 5)


def test_the_noise_map_follows_the_noise_and_counts_the_gaps():
    rng = np.random.default_rng(1)
    shape = (120, 120)
    foot = lattice(shape)
    sigma = np.where(np.indices(shape)[1] < 60, 1.0, 3.0)        # a bright half
    images = [np.where(foot, rng.normal(0.0, 1.0, shape) * sigma, np.nan) for _ in range(3)]
    outline = seg.field_outline(foot)
    kernel = seg.psf_kernel(5.2)
    noise = seg.NoiseMap(outline, 16, images=images).of_filtered(kernel)
    truth = np.nanstd([seg.filtered(np.where(foot, rng.normal(0.0, 1.0, shape), np.nan), kernel)[8:-8, 8:-8]
                       for _ in range(20)])
    assert np.nanmedian(noise[20:100, 10:40]) == pytest.approx(truth, rel=0.15)
    assert np.nanmedian(noise[20:100, 80:110]) == pytest.approx(3 * truth, rel=0.15)
    one = seg.NoiseMap(outline, 16, variance=np.where(foot, sigma ** 2, np.nan)).of_filtered(kernel)
    assert np.nanmedian(one[20:100, 10:40]) == pytest.approx(truth, rel=0.25)
    assert np.isnan(noise[~outline]).all()
    with pytest.raises(ValueError):
        seg.NoiseMap(outline, 16)


def test_a_source_on_gaps_keeps_its_place_in_the_filtered_image():
    shape = (80, 80)
    foot = lattice(shape)
    yy, xx = np.indices(shape)
    source = np.where(foot, np.exp(-0.5 * ((xx - 39.0) ** 2 + (yy - 46.0) ** 2) / 2.2 ** 2), np.nan)
    smooth = seg.filtered(source, seg.psf_kernel(5.2))
    peak = np.unravel_index(np.nanargmax(smooth), shape)
    assert abs(peak[1] - 39) <= 1 and abs(peak[0] - 46) <= 1
    assert np.isfinite(smooth[seg.field_outline(foot)]).all()


def test_the_threshold_keeps_the_false_detections_and_finds_a_source_on_gaps():
    rng = np.random.default_rng(3)
    shape = (160, 160)
    foot = lattice(shape)
    outline = seg.field_outline(foot)
    kernel = seg.psf_kernel(5.2)
    element = np.pi * 2.6 ** 2
    yy, xx = np.indices(shape)
    source = 8.0 * np.exp(-0.5 * ((xx - 60.0) ** 2 + (yy - 90.0) ** 2) / 2.2 ** 2)
    images = [np.where(foot, rng.normal(0.0, 1.0, shape), np.nan) for _ in range(3)]
    white = np.where(foot, source + rng.normal(0.0, 1.0, shape), np.nan)
    noise = seg.NoiseMap(outline, 10.4, images=images)
    real = seg.snr_map(white, noise, kernel)
    nulls = [seg.snr_map(i, noise, kernel) for i in images]
    find = lambda snr, k: seg.extract(snr, k, outline, 5)
    k = seg.calibrated_threshold(nulls, real, outline, element, find)
    assert seg.gauss_threshold(outline, element) <= k < 8.0
    objects, segmap = find(real, k)
    assert len(objects) == 1
    assert segmap[90, 60] == 1 and abs(objects["x"][0] - 60) < 1.5 and abs(objects["y"][0] - 90) < 1.5
    assert sum(len(find(sign * n, k)[0]) for n in nulls for sign in (1, -1)) <= 3
    assert not segmap[~outline].any()
    assert seg.calibrated_threshold([], real, outline, element, find) == seg.gauss_threshold(outline, element)


def scene(rng, shape, sources):
    """white image on fibre footprints with unit noise, and three difference images"""
    foot = lattice(shape)
    yy, xx = np.indices(shape)
    light = sum(peak * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / width ** 2) for x, y, width, peak in sources)
    white = np.where(foot, light + rng.normal(0.0, 1.0, shape), np.nan)
    images = [np.where(foot, rng.normal(0.0, 1.0, shape), np.nan) for _ in range(3)]
    return white, images, seg.field_outline(foot)


def test_the_large_pass_takes_the_galaxy_and_not_the_star():
    rng = np.random.default_rng(5)
    white, images, outline = scene(rng, (200, 200), [(70, 100, 20.0, 2.0), (160, 40, 2.2, 20.0)])
    noise = seg.NoiseMap(outline, 10.4, images=images)
    found = seg.large_pass(white, noise, 10.4)
    assert len(found["objects"]) == 1 and found["segmap"][100, 70] == 1 and found["segmap"][40, 160] == 0
    assert 2.0 < found["threshold"] < 4.5
    # a sky error as large as the galaxy removes it
    assert len(seg.large_pass(white, noise, 10.4, sigma_sky=1.5)["objects"]) == 0
    one = seg.large_pass(white, seg.NoiseMap(outline, 10.4, variance=np.where(np.isfinite(white), 1.0, np.nan)), 10.4)
    assert len(one["objects"]) == 1 and one["segmap"][100, 70] == 1
    flat = seg.median_filtered(np.where(lattice((60, 60)), 3.0, np.nan), 8.0)
    assert np.allclose(flat[np.isfinite(flat)], 3.0)


def test_a_star_on_a_galaxy_is_a_patch_inside_it_and_the_galaxy_keeps_its_pixels():
    rng = np.random.default_rng(7)
    sources = [(70, 100, 20.0, 3.0), (70, 100, 2.2, 25.0), (100, 100, 2.2, 25.0), (160, 40, 2.2, 20.0)]
    white, images, outline = scene(rng, (200, 200), sources)
    noise = seg.NoiseMap(outline, 10.4, images=images)
    large = seg.large_pass(white, noise, 10.4)
    compact = seg.compact_pass(white, noise, 5.2, large)
    arms = [seg.arm_snr(np.where(np.isfinite(white), white + rng.normal(0.0, 0.5, white.shape), np.nan), 5.2, outline)
            for _ in range(2)]
    secure = seg.secure_split(compact["full"], compact["threshold"], arms, 5.2)
    patches = seg.combine_passes(large, compact, 5.2, secure)
    real = [p for p in patches if compact["snr"][int(p["y"]), int(p["x"])] > 6]
    assert [p["rule"] for p in real] == ["large", "compact", "compact"]
    galaxy = real[0]
    child = next(p for p in real[1:] if abs(p["x"] - 100) < 2)
    alone = next(p for p in real[1:] if abs(p["y"] - 40) < 2)
    assert child["parent"] == 0 and alone["parent"] == -1
    assert child["region"].sum() > 5 and not (child["region"] & ~galaxy["region"]).any()    # shared, not taken away
    assert (galaxy["region"] | ~large["segmap"].astype(bool)).all()
    kept, found, segmap = seg.areas(patches, np.isfinite(white), outline, 5.2)
    big, small = 0, kept.index(child)
    assert found[small]["parent"] == big and segmap[100, 100] == small + 1
    assert found[big]["region"][100, 100] == np.isfinite(white[100, 100]) and segmap[100, 70] == 1
    # with one arm only nothing can be found again: the galaxy keeps the star, flagged
    patches = seg.combine_passes(large, compact, 5.2, seg.secure_split(compact["full"], compact["threshold"],
                                                                       arms[:1], 5.2))
    assert not any(p["parent"] >= 0 for p in patches) and patches[0]["blend"] and patches[0]["region"][100, 100]


def test_two_blended_stars_are_one_region_and_two_more_when_the_split_is_secure():
    parent_map = np.zeros((40, 60), np.int32)
    parent_map[15:25, 15:45] = 1
    segmap = parent_map.copy()
    segmap[15:25, 30:45] = 2
    large = dict(objects=[], segmap=np.zeros((40, 60), np.int32))
    compact = dict(objects=[dict(x=22.0, y=20.0), dict(x=38.0, y=20.0)], segmap=segmap,
                   parents=[dict(x=30.0, y=20.0)], parent_map=parent_map)
    whole, first, second = seg.combine_passes(large, compact, 5.2, lambda point, rivals: True)
    assert whole["parent"] == -1 and not whole["blend"] and np.array_equal(whole["region"], parent_map == 1)
    assert first["parent"] == second["parent"] == 0
    assert np.array_equal(first["region"] | second["region"], whole["region"])
    only = seg.combine_passes(large, compact, 5.2, lambda point, rivals: False)
    assert len(only) == 1 and only[0]["blend"] and np.array_equal(only[0]["region"], parent_map == 1)
    one = seg.combine_passes(large, compact, 5.2, lambda point, rivals: point[0] < 30)
    assert len(one) == 2 and one[0]["blend"] and one[1]["x"] == 22.0


def test_prominence_is_measured_from_the_saddle():
    x = np.arange(60)
    line = 10.0 * np.exp(-0.5 * ((x - 20) / 4.0) ** 2) + 6.0 * np.exp(-0.5 * ((x - 34) / 4.0) ** 2)
    values = np.tile(line, (5, 1))
    saddle = line[20:35].min()
    assert seg.prominence(values, (34, 2), [(20, 2)], 2.0) == pytest.approx(line[32:37].max() - saddle, abs=0.01)
    assert seg.prominence(values, (20, 2), [(34, 2)], 2.0) == pytest.approx(line[18:23].max() - saddle, abs=0.01)


def test_the_areas_are_the_segments_with_one_psf_circle():
    outline = np.zeros((40, 40), bool)
    outline[2:38, 2:38] = True
    footprint = outline & lattice((40, 40))

    def patch(x, y, rule, pixels=(), parent=-1):
        region = np.zeros((40, 40), bool)
        for place in pixels:
            region[place] = True
        return dict(x=x, y=y, rule=rule, region=region, parent=parent, blend=False)

    patches = [patch(30.0, 8.0, "compact"),                                        # its centre is masked
               patch(14.5, 14.5, "large", [(slice(10, 20), slice(10, 20))]),
               patch(20.0, 14.0, "compact", [(14, 20)]),                             # a one-pixel detection beside it
               patch(37.0, 30.0, "compact"),
               patch(12.0, 12.0, "compact", [(12, 12)], parent=1)]
    masked = np.zeros((40, 40), bool)
    masked[8, 30] = True
    kept, found, out_map = seg.areas(patches, footprint, outline, 5.2, masked)
    assert [o["rule"] for o in kept] == ["large", "compact", "compact", "compact"]      # the masked one is dropped
    first, second, third, child = found
    assert not (first["region"] & second["region"]).any()
    assert out_map[14, 20] == 2 and out_map[14, 18] == 1                          # the circle takes only free pixels
    assert (out_map == 2).sum() > 5 and not first["truncated"] and third["truncated"]
    assert not out_map[~outline].any() and not (third["region"] & ~footprint).any()
    assert child["parent"] == 0 and out_map[12, 12] == 4 and first["region"][12, 12] == footprint[12, 12]


def test_a_field_gives_objects_that_the_preparation_can_read():
    rng = np.random.default_rng(11)
    sources = [(70, 100, 20.0, 3.0), (70, 100, 2.2, 25.0), (150, 60, 2.2, 20.0)]
    white, images, outline = scene(rng, (200, 200), sources)
    noise = seg.NoiseMap(outline, 10.4, images=images)
    objects, segmap, found, info = seg.segment_field(white, noise, 5.2, 0.5, parts=[white, white])
    assert info["n_large"] == 1 and info["n_compact"] >= 1 and info["psf_arcsec"] == pytest.approx(2.6)
    big = int(segmap[100, 70]) - 1
    star = int(segmap[60, 150]) - 1
    assert found[big]["rule"] == "large" and found[star]["rule"] == "compact"
    assert objects["npix"][big] > 10 * objects["npix"][star] and objects["flux"][big] > objects["flux"][star]
    assert set(("x", "y", "a", "b", "theta", "flux", "flag")) <= set(objects.dtype.names)
    a, b, angle = seg.moments_ellipse(found[big]["region"], objects["x"][big], objects["y"][big], 0.5)
    assert objects["a"][big] * 4 * 0.5 == pytest.approx(a) and a >= b > 0
    assert info["noise_on_sources_compact"] >= 0


def test_an_area_row_takes_its_spaxels_without_a_size_factor(tmp_path):
    cube = write_cube(tmp_path / "stackcube_1.fit")
    path = tmp_path / "x_targets_mod.fits"
    table = patch_table([("T", 0, 0, 4, 4, 0, "GALAXY")])       # one target, no field row: ExGal would take 3 x
    table.write(path)
    spaxels = np.arange(100, 140)
    areas = [dict(aperture=pm.aperture_of(table[0]), spaxels=spaxels, rule="large", truncated=True)]
    pm.write_for_tables(cube, tmp_path, "x", path, areas=areas)
    patch_map = pm.PatchRegions(path)
    for factor in (3.0, 0.5, 1.0):
        aps_ids, aperture, is_area = patch_map.for_row(table[0], pm.aperture_of(table[0], factor))
        assert is_area and aperture == pm.aperture_of(table[0]) and aps_ids is None     # the ellipse is extracted
    assert len(patch_map.apertures) == 1 and patch_map.area_mask((20, 20)).sum() == len(spaxels)
    rows = fits.getdata(tmp_path / "x_patchmap.fits", "REGIONS")
    assert rows["AREA"][0] and rows["TRUNCATED"][0] and rows["RULE"][0] == "large"
    pm.write_for_tables(cube, tmp_path, "x", path)
    aps_ids, aperture, is_area = pm.PatchRegions(path).for_row(table[0], pm.aperture_of(table[0], 3.0))
    assert not is_area and aperture == pm.aperture_of(table[0], 3.0)
    assert np.array_equal(aps_ids, ids(cube, area=aperture))


def test_a_star_as_a_further_class_of_a_large_galaxy_takes_the_light_not_the_galaxy(tmp_path):
    cube = write_cube(tmp_path / "stackcube_1.fit")
    path = tmp_path / "x_targets_mod.fits"
    sizes = {"large": (40, 16), "small": (8, 6), "cluster": (40, 40), "old": (40, 30)}
    table = patch_table([("T", 0.5 * i, 0, a, b, 20, "STAR") for i, (a, b) in enumerate(sizes.values())])
    table.write(path)
    apertures = [pm.aperture_of(row) for row in table]
    areas = [dict(aperture=a, spaxels=np.arange(100, 140), rule="large", truncated=False) for a in apertures]
    first = table["CLASS"].copy()
    table["CLASS"] = ["GALAXY", "GALAXY", "STAR", ""]                    # the best class, before the rows are split
    place = (apertures[0][0] + 1e-4, apertures[0][1])
    pm.add_classes(areas, table, [(apertures[0], *place)])
    table["CLASS"] = first
    pm.write_for_tables(cube, tmp_path, "x", path, areas=areas)
    large, small, cluster, old = (pm.PatchRegions(path).star_core(row) for row in table)
    assert large == [*place, 20.0, 10.0, 20.0]                          # half of the long axis, the short one not below 10
    assert small is None                                                # compact: the whole area
    assert cluster is None                                              # STAR is the best class: the whole area
    assert old is None                                                  # best class not known


def test_a_patch_and_the_patch_inside_it_both_keep_the_shared_spaxels(tmp_path):
    cube = write_cube(tmp_path / "stackcube_1.fit")
    path = tmp_path / "x_targets_mod.fits"
    table = patch_table([("T", 0, 0, 6, 6, 0, "GALAXY"), ("T", 0, 0, 2, 2, 0, "STAR")])
    table.write(path)
    whole, inside = np.arange(100, 140), np.arange(110, 114)
    areas = [dict(aperture=pm.aperture_of(table[0]), spaxels=whole, rule="large", truncated=False, parent_id=0,
                  blend=True),
             dict(aperture=pm.aperture_of(table[1]), spaxels=inside, rule="compact", truncated=False,
                  parent_id=int(table["id"][0]), blend=False)]
    pm.write_for_tables(cube, tmp_path, "x", path, areas=areas)
    patch_map = pm.PatchRegions(path)
    for row, spaxels in zip(table, (whole, inside)):
        aps_ids, aperture, is_area = patch_map.for_row(row, pm.aperture_of(row, 3.0))
        assert is_area and aps_ids is None and aperture == pm.aperture_of(row)
    regions = fits.getdata(tmp_path / "x_patchmap.fits", "REGIONS")
    assert np.array_equal(regions["SPAXELS"][0], whole) and np.array_equal(regions["SPAXELS"][1], inside)
    rows = fits.getdata(tmp_path / "x_patchmap.fits", "REGIONS")
    assert list(rows["PARENT"]) == [0, int(table["id"][0])] and list(rows["BLEND"]) == [True, False]


def test_the_preparation_takes_objects_and_areas_from_the_detection(tmp_path, monkeypatch):
    from astropy.table import Table
    from astropy.wcs import WCS

    from PyAPS import aps_ifu_prepare

    shape = (160, 160)
    rng = np.random.default_rng(2)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype, wcs.wcs.crval, wcs.wcs.crpix = ["RA---TAN", "DEC--TAN"], [150.0, 30.0], [80.0, 80.0]
    wcs.wcs.cdelt = [-0.5 / 3600.0, 0.5 / 3600.0]
    cube = tmp_path / "stackcube_1.fit"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((2,) + shape, np.float32), name="RED_DATA")]).writeto(cube)
    white, images, outline = scene(rng, shape, [(60, 80, 16.0, 3.0), (120, 40, 2.2, 25.0)])
    fits.writeto(tmp_path / "H_white.fits", white.astype(np.float32), wcs.to_header())
    monkeypatch.setattr(seg, "slit_correction",
                        lambda infiles, header, size, **kw: ([np.zeros(size)] * 3, [0.0] * 3, []))
    monkeypatch.setattr(seg, "field_noise",
                        lambda infiles, image, header, edge, psf, pix, maps, **kw: seg.NoiseMap(edge, 2 * psf,
                                                                                                images=images))
    monkeypatch.setattr(seg, "arm_images", lambda infiles, size, corrections, **kw: [white, white])
    stage = aps_ifu_prepare.ifu_seg2d.__new__(aps_ifu_prepare.ifu_seg2d)
    stage.infiles, stage.whiteimage, stage.white_flags = [str(cube)], str(tmp_path / "H_white.fits"), {}
    stage._seg2d_est, stage.region = dict(fwhm_pix=5.2), "segment"
    objects, segmap = stage._segment_extract(white, np.zeros(shape, bool), wcs)
    assert segmap.shape == shape and len(stage.segment_areas) == len(objects) >= 2
    assert stage.segment_info["n_large"] == 1 and stage.segment_info["psf_arcsec"] == pytest.approx(2.6)
    table = Table(objects)
    table["label"] = np.arange(len(table)) + 1
    table.sort("flux", reverse=True)
    for name, value in (("id", np.arange(len(table)) + 1), ("RA_icrs", 150.0), ("DEC_icrs", 30.0),
                        ("A_world", 0.0), ("B_world", 0.0), ("angle", 0.0), ("type", "T")):
        table[name] = value
    stage._area_rows(table, 0.5 / 3600.0)
    assert len(stage.area_regions) == len(table)
    # the table ellipse is then the one around the area, about its own centre
    rows = table.copy()
    stage.extc_wcs = wcs
    stage._area_ellipses(rows)
    big = int(np.argmax([len(a["spaxels"]) for a in stage.area_regions]))
    region = stage.area_regions[big]["region"]
    x, y = wcs.world_to_pixel_values(rows["RA_icrs"][big], rows["DEC_icrs"][big])
    covered = seg.inside_ellipse(region.shape, float(x), float(y), rows["A_world"][big] * 3600,
                                 rows["B_world"][big] * 3600, rows["angle"][big], 0.5)
    assert covered[region].mean() > 0.999
    assert stage.area_regions[big]["aperture"] == pm.aperture_of(rows[big])
    big = int(np.argmax([len(a["spaxels"]) for a in stage.area_regions]))
    assert stage.area_regions[big]["rule"] == "large" and table["A_world"][big] * 3600.0 > 10
    # a cube of another size: the ellipses stay
    stage.infiles = [str(tmp_path / "other.fit")]
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((2, 8, 8), np.float32))]).writeto(stage.infiles[0])
    assert stage._segment_extract(white, np.zeros(shape, bool), wcs) is None and stage.segment_areas == []


def test_the_ellipse_holds_every_corner_of_the_area_and_no_more_than_needed():
    block = np.zeros((40, 40), bool)
    block[10:14, 8:28] = True                                                   # a 20 x 4 rectangle
    x, y, a, b, angle = seg.enclosing_ellipse(block, 1.0)
    assert (x, y) == (pytest.approx(17.5, abs=1e-3), pytest.approx(11.5, abs=1e-3))
    assert a == pytest.approx(20 * np.sqrt(2), rel=1e-3) and b == pytest.approx(4 * np.sqrt(2), rel=1e-3)
    assert angle == pytest.approx(0.0, abs=0.1)
    crooked = np.zeros((40, 40), bool)
    crooked[5:30, 5:8] = True
    crooked[27:30, 5:25] = True
    x, y, a, b, angle = seg.enclosing_ellipse(crooked, 0.5)
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    ys, xs = np.nonzero(crooked)
    for dx in (-0.5, 0.5):
        for dy in (-0.5, 0.5):
            u, v = (xs + dx - x) * c + (ys + dy - y) * s, -(xs + dx - x) * s + (ys + dy - y) * c
            radius = (u / (a / 2 / 0.5)) ** 2 + (v / (b / 2 / 0.5)) ** 2
            assert radius.max() <= 1 + 1e-6
    assert seg.inside_ellipse(crooked.shape, x, y, a, b, angle, 0.5)[crooked].all()
