"""The 3D line search runs over each arm's wavelength stretch of the joined cube and does not fail silently."""
import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from PyAPS import aps_ifu_prepare, aps_ifu_seg3d as seg3d

NY, NX = 48, 48
BLUE_HR, RED_HR = (3985.0, 4680.0), (5930.0, 6825.0)
BLUE_LR, RED_LR = (5500.0, 5960.0), (5790.0, 6300.0)


def header():
    h = fits.Header()
    for key, value in (("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", 150.0), ("CRVAL2", 30.0),
                       ("CRPIX1", 24.0), ("CRPIX2", 24.0), ("CD1_1", -0.5 / 3600), ("CD2_2", 0.5 / 3600)):
        h[key] = value
    return h


def fake_loader(lines, loads):
    """noise cubes with Gaussian lines: lines = [(wavelength, y, x, peak)]"""
    def load(infiles, lmin, lmax, **kwargs):
        loads.append((infiles[0], lmin, lmax))
        wave = np.arange(lmin, lmax, 1.0)
        rng = np.random.default_rng(int(lmin))
        data = rng.normal(0, 1, (len(wave), NY, NX))
        yy, xx = np.mgrid[:NY, :NX]
        for centre, y, x, peak in lines:
            if lmin < centre < lmax:
                spatial = np.exp(-0.5 * ((yy - y) ** 2 + (xx - x) ** 2) / 2.0 ** 2)
                data += peak * np.exp(-0.5 * ((wave - centre) / 2.0) ** 2)[:, None, None] * spatial
        return seg3d.Cube(data, np.ones_like(data), header(), wave, np.ones((NY, NX)), np.ones((NY, NX)))
    return load


def use_loader(monkeypatch, load):
    """the search reads the arms once, as a joined cube; `load` stands for one arm (channels of 1 A)"""
    def joined(files, lmin, lmax, **kwargs):
        span = seg3d._native_wave_range
        parts = [load([f], *span(f), **kwargs) for f in sorted(files, key=lambda f: span(f)[0])]
        wave = np.arange(min(c.wave[0] for c in parts), max(c.wave[-1] for c in parts) + 0.5, 1.0)
        data = np.zeros((len(wave), NY, NX))
        ivar = np.zeros_like(data)
        for c in parts:
            at = np.rint(c.wave - wave[0]).astype(int)
            data[at], ivar[at] = c.data, c.ivar
        return seg3d.Cube(data, ivar, parts[0].header, wave, parts[0].collapse, parts[0].collapse_ivar)
    monkeypatch.setattr(seg3d, "load_wavelength_range", joined)


def search(tmp_path, monkeypatch, ranges, lines, **kwargs):
    files = [f"arm{i}.fit" for i in range(len(ranges))]
    loads = []
    use_loader(monkeypatch, fake_loader(lines, loads))
    monkeypatch.setattr(seg3d, "_native_wave_range", dict(zip(files, ranges)).get)
    out = seg3d.run_seg3d(files, "x", str(tmp_path), spatial_bin=1, pixscale_arcsec=1.0, spatial_fwhm_arcsec=4.0,
                          continuum_method="median", no_bright_mask=True, **kwargs)
    return out, files, loads


def near(table, wave, x, y):
    return table[(np.abs(table["wave_A"] - wave) <= 3) & (np.abs(table["ix"] - x) <= 2) & (np.abs(table["iy"] - y) <= 2)]


def test_every_high_resolution_arm_is_searched_on_its_own_grid(tmp_path, monkeypatch):
    lines = [(4363.0, 12, 14, 4.0), (6563.0, 30, 32, 4.0)]
    out, files, loads = search(tmp_path, monkeypatch, [RED_HR, BLUE_HR], lines)
    assert loads == [(files[1], *BLUE_HR), (files[0], *RED_HR)]          # one read; each arm then searched without the gap
    assert out["ranges"] == [BLUE_HR, RED_HR]
    assert len(near(out["table"], 4363.0, 14, 12)) == 1 and len(near(out["table"], 6563.0, 32, 30)) == 1


def test_a_line_in_the_overlap_of_two_arms_is_one_candidate(tmp_path, monkeypatch):
    out, _, loads = search(tmp_path, monkeypatch, [BLUE_LR, RED_LR], [(5875.0, 20, 22, 5.0)])
    assert len(loads) == 2
    assert len(near(out["table"], 5875.0, 22, 20)) == 1
    assert all(n_pos >= n_neg >= 0 for _, n_pos, n_neg, _ in out["purity_scan"][:1])


def test_limits_clip_the_arms_and_leave_out_one_that_adds_nothing(tmp_path, monkeypatch):
    files = ["b", "r"]
    monkeypatch.setattr(seg3d, "_native_wave_range", dict(zip(files, [BLUE_LR, RED_LR])).get)
    assert seg3d.arm_ranges(files) == [("b", *BLUE_LR), ("r", *RED_LR)]
    assert seg3d.arm_ranges(files, 5600.0, 6000.0) == [("b", 5600.0, 5960.0), ("r", 5790.0, 6000.0)]
    assert seg3d.arm_ranges(files, 5600.0, 5965.0) == [("b", 5600.0, 5960.0)]          # red adds 5 A only
    with pytest.raises(ValueError, match="overlap"):
        seg3d.arm_ranges(files, 7000.0, 8000.0)


def test_merging_arms_keeps_the_stronger_measurement_and_other_lines():
    make = lambda wave, snr, arm, ix=5: seg3d.Candidate(0, 5, ix, wave, snr, 9, arm=arm)
    kept = seg3d.merge_arm_candidates([make(5875, 7, 0), make(5877, 9, 1), make(5900, 6, 1), make(5875, 8, 1, ix=20),
                                       make(5878, 6.5, 1)])
    assert sorted((c.wave, c.snr) for c in kept) == [(5875, 8), (5877, 9), (5878, 6.5), (5900, 6)]


@pytest.mark.parametrize("value, expected", [("None", None), ("none", None), ("3700.0", 3700.0)])
def test_the_range_options_accept_none(value, expected):
    assert aps_ifu_prepare._float_or_none(value) == expected


def test_a_failure_of_the_search_fails_the_step_and_is_recorded(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("no usable channel")

    monkeypatch.setattr(seg3d, "run_seg3d", broken)
    params = tmp_path / "params.json"
    params.write_text(json.dumps({}))
    patch = tmp_path / "x_targets.fits"
    row = (1, 150.0, 30.0, 0.01, 0.01, 0.0, 1.0, "T", [0.01] * 3, [1e-4] * 3, [0] * 3, ["GALAXY"] * 3)
    columns = "id RA_icrs DEC_icrs A_world B_world angle flag type Z ZERR ZWARN CLASS".split()
    table = Table(rows=[row], names=columns)
    table.replace_column("type", np.array(["T"], dtype="S1"))
    table.write(patch)
    with pytest.raises(RuntimeError, match="no usable channel"):
        aps_ifu_prepare.ifu_worker_prepare([str(tmp_path / "a.fit")], "x", str(tmp_path) + "/", str(patch),
                                           IFU_params=str(params), seg3d=True, seg2d=False, class_patch=False)
    assert "no usable channel" in fits.getheader(tmp_path / "x_seg3d_candidates.fits", 1)["SEG3DERR"]


def gappy_loader(lines, loads, step=7, radius=2.6):
    """one undithered pointing: data only in discs (about a third of the spaxels), nothing between the fibres"""
    full = fake_loader(lines, loads)

    def load(infiles, lmin, lmax, **kwargs):
        cube = full(infiles, lmin, lmax, **kwargs)
        yy, xx = np.mgrid[:NY, :NX]
        covered = np.zeros((NY, NX), bool)
        for cy in range(3, NY, step):
            for cx in range(3, NX, step):
                covered |= (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
        cube.ivar = cube.ivar * covered[None]
        cube.data = cube.data * covered[None]
        return cube
    return load


def test_a_line_is_found_on_an_undithered_cube(tmp_path, monkeypatch):
    loads = []
    use_loader(monkeypatch, gappy_loader([(5000.0, 24, 24, 30.0)], loads))
    monkeypatch.setattr(seg3d, "_native_wave_range", {"a": (4800.0, 5200.0)}.get)
    out = seg3d.run_seg3d(["a"], "x", str(tmp_path), spatial_bin=4, pixscale_arcsec=0.5, no_bright_mask=True)
    found = out["table"][np.abs(out["table"]["wave_A"] - 5000.0) <= 3]
    assert len(found) >= 1 and abs(found["ix"][0] - 6) <= 1 and abs(found["iy"][0] - 6) <= 1


def test_nothing_searchable_is_a_failure_not_an_empty_list(tmp_path, monkeypatch):
    loads = []
    use_loader(monkeypatch, gappy_loader([], loads, step=30, radius=0.2))
    monkeypatch.setattr(seg3d, "_native_wave_range", {"a": (4800.0, 5200.0)}.get)
    with pytest.raises(RuntimeError, match="nothing was searched"):
        seg3d.run_seg3d(["a"], "x", str(tmp_path), spatial_bin=1, pixscale_arcsec=1.0, no_bright_mask=True)


def test_a_partial_bin_is_scaled_to_the_full_area():
    data, ivar = np.ones((3, 4, 4)), np.ones((3, 4, 4))
    ivar[:, :, 2:] = 0                                                  # half of the bin has data
    flux, weight = seg3d.bin_cube_spatial(data, ivar, 4)
    np.testing.assert_allclose(flux, 16.0)                             # as if all 16 sub-pixels had the mean
    np.testing.assert_allclose(weight, 1.0 / 32.0)                     # variance 8 * 2^2
    ivar[:, :3] = 0                                                     # 2 of 16: too little
    assert not seg3d.bin_cube_spatial(data, ivar, 4)[1].any()


def test_the_noise_is_the_scatter_of_the_data_not_the_propagated_one():
    rng = np.random.default_rng(1)
    cube = rng.normal(0, 1, (6, 20, 20)) * np.array([1.0, 1.0, 3.0, 1.0, 0.5, 1.0])[:, None, None]
    cube[3] = 0                                                         # a layer without data
    noise = seg3d.measured_noise(cube, np.ones((20, 20), bool))
    np.testing.assert_allclose(noise, [1.0, 1.0, 3.0, 1.75, 0.5, 1.0], rtol=0.15)


def test_the_median_continuum_removes_structure_and_keeps_a_line():
    wave = np.arange(4000.0, 5000.0, 1.0)
    spectrum = 10 + 0.01 * (wave - 4000) + 8 * np.exp(-0.5 * ((wave - 4500) / 3.0) ** 2)
    data = np.tile(spectrum[:, None, None], (1, 2, 2))
    ivar = np.ones_like(data)
    ivar[200:260] = 0
    resid = seg3d.continuum_subtract_median(data, ivar, 1.0)
    assert abs(resid[500, 0, 0] - 8) < 0.2 and np.abs(resid[600:800]).max() < 0.2   # away from the ends of the spectrum
    assert not resid[200:260].any()


def test_the_same_input_gives_the_same_table(tmp_path, monkeypatch):
    lines = [(4363.0, 12, 14, 4.0), (6563.0, 30, 32, 4.0)]
    first, _, _ = search(tmp_path, monkeypatch, [BLUE_HR, RED_HR], lines)
    second, _, _ = search(tmp_path, monkeypatch, [BLUE_HR, RED_HR], lines)
    assert first["table"].colnames == second["table"].colnames
    for name in first["table"].colnames:
        np.testing.assert_array_equal(np.asarray(first["table"][name]), np.asarray(second["table"][name]))


def fake_exposures(lines):
    """three exposures of fibres on a 1 arcsec grid; lines = [(wavelength, y, x, peak, exposures with it)]"""
    def read(cube_file):
        wcs = seg3d.WCS(header())
        yy, xx = np.mgrid[0:NY, 0:NX]
        sky = wcs.pixel_to_world(xx.ravel(), yy.ravel())
        wave = np.arange(4800.0, 5200.0, 1.0)
        out = []
        for i in range(3):
            data = np.random.default_rng(10 + i).normal(0, 1, (NY * NX, len(wave)))
            for centre, y, x, peak, present in lines:
                if i in present:
                    near = (yy.ravel() - y) ** 2 + (xx.ravel() - x) ** 2 <= 4
                    data[near] += peak * np.exp(-0.5 * ((wave - centre) / 2.0) ** 2)
            out.append(dict(wave=wave, ra=sky.ra.deg, dec=sky.dec.deg, data=data, ivar=np.ones_like(data)))
        return out
    return read


def run_with_exposures(tmp_path, monkeypatch, exposures):
    use_loader(monkeypatch, fake_loader([(4900.0, 12, 14, 8.0), (5050.0, 30, 32, 8.0)], []))
    monkeypatch.setattr(seg3d, "_native_wave_range", {"a": (4800.0, 5200.0)}.get)
    monkeypatch.setattr(seg3d, "read_exposures", exposures)
    monkeypatch.setattr(seg3d.fits, "getheader", lambda *args: fits.Header())
    return seg3d.run_seg3d(["a"], "x", str(tmp_path), spatial_bin=1, pixscale_arcsec=1.0, spatial_fwhm_arcsec=4.0,
                           no_bright_mask=True)["table"]


def test_a_line_of_one_exposure_only_is_a_cosmic_ray(tmp_path, monkeypatch):
    exposures = fake_exposures([(4900.0, 12, 14, 4.0, (0, 1, 2)), (5050.0, 30, 32, 12.0, (1,))])
    table = run_with_exposures(tmp_path, monkeypatch, exposures)
    assert len(near(table, 4900.0, 14, 12)) == 1 and len(near(table, 5050.0, 32, 30)) == 0
    assert near(table, 4900.0, 14, 12)["exposure_snr"][0] >= seg3d.MIN_EXPOSURE_SNR


def test_without_single_exposures_candidates_stay_listed_but_are_not_promoted(tmp_path, monkeypatch):
    table = run_with_exposures(tmp_path, monkeypatch, lambda cube_file: [])
    assert len(near(table, 5050.0, 32, 30)) == 1 and np.isnan(table["exposure_snr"]).all()
    patches = Table(dict(id=[1], RA_icrs=[150.5], DEC_icrs=[30.5], A_world=[1e-3], B_world=[1e-3], angle=[0.0],
                         flag=[0.0], type=["T"], Z=[[np.nan] * 3], ZERR=[[np.nan] * 3], ZWARN=[[np.nan] * 3],
                         CLASS=[[""] * 3]))
    assert seg3d.merge_into_patch_table(patches, table, min_snr=6.0, class_ntop=3)[1] == 0


def test_the_strongest_exposure_is_left_out():
    term = lambda snr: (np.array([[snr]]), np.array([[1.0]]))       # one position, one width, unit norm
    assert seg3d.snr_without_strongest([term(10.0), term(0.1), term(-0.1)]) == pytest.approx(0.0)
    assert seg3d.snr_without_strongest([term(4.0), term(4.0), term(4.0)]) == pytest.approx(4.0 * np.sqrt(2))
    assert np.isnan(seg3d.snr_without_strongest([term(10.0)]))


def test_the_width_of_a_broad_line_is_found_in_the_exposures(tmp_path, monkeypatch):
    """a line much broader than the narrowest window keeps its signal without the strongest exposure"""
    exposure = fake_exposures([])("a")[0]
    wave, dec = exposure["wave"], exposure["dec"][12 * NX + 14]
    ra = exposure["ra"][12 * NX + 14]
    broad = 3.0 * np.exp(-0.5 * ((wave - 4900.0) / 4.0) ** 2)
    exposure["data"] = exposure["data"] * 0 + broad
    terms = [seg3d._exposure_terms(exposure, ra, dec, 4900.0, [n * 1.0 for n in seg3d.TRIAL_HALF_WIDTHS],
                                   2.5, 1.1, seg3d.TRIAL_OFFSETS_ARCSEC)] * 3
    narrow = [seg3d._exposure_terms(exposure, ra, dec, 4900.0, [1.5], 2.5, 1.1, seg3d.TRIAL_OFFSETS_ARCSEC)] * 3
    assert seg3d.snr_without_strongest(terms) > 1.3 * seg3d.snr_without_strongest(narrow)


def test_the_templates_follow_the_instrument_and_the_line_velocity(monkeypatch):
    wave = np.arange(5800.0, 6800.0, 0.25)
    widths = seg3d.line_template_widths("no_such_file.fit", wave)          # low resolution when not said
    assert len(widths) == 3 and widths[0] < widths[1] < widths[2]          # 50 km/s is inside the instrument
    assert widths[0] == pytest.approx(6299.9 / 2500 / 0.25, rel=0.01)
    assert widths[2] == pytest.approx(np.hypot(6299.9 / 2500, 6299.9 * 500 / 299792.458) / 0.25, rel=0.01)
    monkeypatch.setattr(seg3d.fits, "getheader", lambda *args: fits.Header([("MODE", "HIGHRES")]))
    high = seg3d.line_template_widths("x.fit", wave)
    assert len(high) == 4                                                  # high resolution sees 50 km/s
    assert high[1] == pytest.approx(np.hypot(6299.9 / 20000, 6299.9 * 50 / 299792.458) / 0.25, rel=0.01)


def test_a_broad_line_is_found(tmp_path, monkeypatch):
    loads = []
    plain = fake_loader([], loads)

    def load(infiles, lmin, lmax, **kwargs):
        cube = plain(infiles, lmin, lmax, **kwargs)
        yy, xx = np.mgrid[:NY, :NX]
        spatial = np.exp(-0.5 * ((yy - 20) ** 2 + (xx - 22) ** 2) / 2.0 ** 2)
        cube.data += 1.0 * np.exp(-0.5 * ((cube.wave - 5000.0) / 7.0) ** 2)[:, None, None] * spatial
        return cube
    use_loader(monkeypatch, load)
    monkeypatch.setattr(seg3d, "_native_wave_range", {"a": (4800.0, 5200.0)}.get)
    table = seg3d.run_seg3d(["a"], "x", str(tmp_path), spatial_bin=1, pixscale_arcsec=1.0, spatial_fwhm_arcsec=4.0,
                            continuum_method="median", no_bright_mask=True, min_exposure_snr=0)["table"]
    found = table[(np.abs(table["wave_A"] - 5000.0) <= 8) & (np.abs(table["ix"] - 22) <= 2)
                  & (np.abs(table["iy"] - 20) <= 2)]
    assert len(found) == 1


def test_the_window_of_a_wide_template_is_tried(monkeypatch):
    seen = []
    real = seg3d._exposure_terms

    def terms(exposure, ra, dec, wave, half_widths_A, *args, **kwargs):
        seen.append(max(half_widths_A))
        return real(exposure, ra, dec, wave, half_widths_A, *args, **kwargs)
    monkeypatch.setattr(seg3d, "_exposure_terms", terms)
    monkeypatch.setattr(seg3d, "read_exposures", fake_exposures([]))
    monkeypatch.setattr(seg3d.fits, "getheader", lambda *args: fits.Header())
    cand = seg3d.Candidate(ix=14, iy=12, iwave=100, wave=4900.0, snr=10.0, npix=5, template_fwhm_pix=60.0, arm=0)
    seg3d.check_exposures([cand], seg3d.WCS(header()), ["a"], [0.5], vacuum=False, pixscale_arcsec=1.0)
    assert seen and seen[0] == pytest.approx(15.0)


def test_a_place_only_one_exposure_covers_is_not_chosen():
    """a cosmic ray where the other exposures have no fibre is still checked"""
    def term(values):                                    # two trial places, one width; 0 = no fibre there
        values = np.array(values, float)[:, None]
        return values, (values != 0).astype(float)
    ray, other = term([0.5, 30.0]), term([0.2, 0.0])
    assert seg3d.snr_without_strongest([ray, other]) == pytest.approx(0.2)
    assert np.isnan(seg3d.snr_without_strongest([ray, term([0.0, 0.0])]))



def test_the_flipped_side_takes_the_same_exposure_test(monkeypatch):
    """a negative spike of one exposure fails it, a negative feature all exposures share passes it"""
    exposures = fake_exposures([(4900.0, 12, 14, -4.0, (0, 1, 2)), (5050.0, 30, 32, -12.0, (1,))])
    monkeypatch.setattr(seg3d, "read_exposures", exposures)
    monkeypatch.setattr(seg3d.fits, "getheader", lambda *args: fits.Header())
    make = lambda wave, x, y: seg3d.Candidate(iwave=0, iy=y, ix=x, wave=wave, snr=10.0, npix=5, arm=0,
                                              template_fwhm_pix=3.0)
    shared, ray = make(4900.0, 14, 12), make(5050.0, 32, 30)
    args = (seg3d.WCS(header()).celestial, ["a"], [1.0])
    seg3d.check_exposures([shared, ray], *args, vacuum=False, pixscale_arcsec=1.0, sign=-1.0)
    assert shared.exposure_snr >= seg3d.MIN_EXPOSURE_SNR > ray.exposure_snr
    seg3d.check_exposures([shared], *args, vacuum=False, pixscale_arcsec=1.0)
    assert shared.exposure_snr < 0                                  # as a positive line it is not there
    ray.snr, shared.snr = 20.0, 8.0
    assert seg3d.loudest_passing([ray, shared], 3.0, 6.0, *args, vacuum=False, pixscale_arcsec=1.0) == 8.0
    assert seg3d.loudest_passing([ray], 3.0, 6.0, *args, vacuum=False, pixscale_arcsec=1.0) == 6.0
    copy = make(4900.0, 14, 12)
    seg3d.check_copies([shared, copy], *args, vacuum=False, pixscale_arcsec=1.0, sign=-1.0)
    assert copy.exposure_snr == shared.exposure_snr


def test_the_purity_scans_count_only_what_passes_the_exposure_test(tmp_path, monkeypatch):
    """a line of one exposure only is in no purity count, of either sign"""
    seen = {}
    real = seg3d.post_veto_purity_scan

    def spy(arm_lists, thresholds, **kwargs):
        seen["lists"] = arm_lists
        return real(arm_lists, thresholds, **kwargs)

    monkeypatch.setattr(seg3d, "post_veto_purity_scan", spy)
    exposures = fake_exposures([(4900.0, 12, 14, 4.0, (0, 1, 2)), (5050.0, 30, 32, 12.0, (1,))])
    run_with_exposures(tmp_path, monkeypatch, exposures)
    everything = [c for lists in seen["lists"] for pos, neg in lists.values() for c in pos + neg]
    assert everything and all(c.exposure_snr >= seg3d.MIN_EXPOSURE_SNR for c in everything)
    assert not any(abs(c.wave - 5050.0) < 5 and c.ix == 32 for c in everything)


def test_the_exposures_are_read_as_pyaps_reads_them(monkeypatch):
    calls = []
    monkeypatch.setattr(seg3d, "resolve_single_exposure_files", lambda cube: ["one", "two"])
    monkeypatch.setattr(seg3d.aps_ifu_positions, "placement_column", lambda cubes: "TARG")
    monkeypatch.setattr(seg3d.aps_ifu_seg3d_verify, "load_single",
                        lambda path, pair, noss: calls.append((path, pair, noss)) or {"wave": np.arange(3)})
    assert len(seg3d.read_exposures("cube")) == 2
    assert calls == [("one", "TARG", False), ("two", "TARG", False)]


def test_one_channel_alone_beats_the_line_spread_function_only_for_a_spike():
    wave = np.arange(5000.0, 5040.0, 0.5)
    data = np.zeros((len(wave), 7, 7), np.float32)
    line = np.exp(-0.5 * ((np.arange(len(wave)) - 30) / (2.2 / 2.3548 / 0.5)) ** 2)
    data[:, 3, 3] = 10 * line
    data[60, 3, 3] = 10
    ivar = np.ones_like(data)
    real = seg3d.Candidate(30, 3, 3, float(wave[30]), 9.0, 9)
    spike = seg3d.Candidate(60, 3, 3, float(wave[60]), 9.0, 9)
    for sign, cube in ((1.0, data), (-1.0, -data)):
        kept = seg3d.spike_veto([real, spike], cube, ivar, lambda c: 2.2, 0.5, 1.0, sign)
        assert [c.iwave for c in kept] == [30]
    assert len(seg3d.spike_veto([spike], data, ivar, lambda c: None, 0.5, 1.0)) == 1      # no calibration: kept
    broad = data.copy()
    broad[:, 3, 3] = 10 * np.exp(-0.5 * ((np.arange(len(wave)) - 30) / 12.0) ** 2)
    assert len(seg3d.spike_veto([real], broad, ivar, lambda c: 2.2, 0.5, 1.0)) == 1       # a broad line passes


def test_the_width_is_that_of_the_spaxel_at_the_centre_of_the_bin():
    asked = []

    class Source:
        curves = np.empty((10, 10), object)

        def fwhm_at(self, iy, ix, wave):
            asked.append((iy, ix, float(wave)))
            return 2.5

    cube = seg3d.Cube(None, None, None, np.array([5000.0, 5001.0]), None, None, source=Source())
    at = seg3d.lsf_of(cube, 4)
    assert at(seg3d.Candidate(1, 1, 2, 5001.0, 9.0, 9)) == 2.5 and asked == [(6, 9, 5001.0)]
    assert seg3d.lsf_of(seg3d.Cube(None, None, None, np.array([5000.0]), None, None), 4)(
        seg3d.Candidate(0, 0, 0, 5000.0, 9.0, 9)) is None


def test_the_point_source_template_grows_with_the_seeing_and_holds_the_fibre():
    narrow = seg3d.point_source_kernel([0.8], 1.3, 0.5, 4)
    wide = seg3d.point_source_kernel([2.5], 1.3, 0.5, 4)
    for kernel in (narrow, wide):
        centre = kernel.shape[0] // 2
        assert kernel.shape[0] % 2 == 1 and kernel[centre, centre] == 1.0
        np.testing.assert_allclose(kernel, kernel[::-1, ::-1])
        np.testing.assert_allclose(kernel, kernel.T)
    assert wide.sum() > narrow.sum() > 1.0
    fine = seg3d.point_source_kernel([0.01], 1.3, 0.1, 1)           # no seeing: the face of the fibre
    half = fine.shape[0] // 2
    width = (fine[half] > 0.5).sum() * 0.1
    assert width == pytest.approx(2.6, abs=0.2)


def test_a_two_dimensional_template_gives_what_the_separable_one_gives():
    rng = np.random.default_rng(1)
    data, ivar = rng.normal(0, 1, (12, 15, 15)), np.ones((12, 15, 15))
    k = seg3d._gauss_kernel_1d(1.2)
    a = seg3d.matched_filter_snr(data, ivar, 1.2, 1.0)
    b = seg3d.matched_filter_snr(data, ivar, 1.2, 1.0, spatial_kernel=np.outer(k, k))
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9)
