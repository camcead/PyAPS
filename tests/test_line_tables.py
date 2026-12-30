"""Emission-line tables: values under the right line names, NaN for lines not observed, switches in the headers (IFU and MOS)"""
import numpy as np
import pytest
from astropy.io import fits

from PyAPS import aps_line_flux

C = 299792.458
WAVES = {"Hb": 4861.3, "O3": 5006.8}


def _spectrum(emi, gap, fluxes=None):
    """H-beta and [O III] of flux 100 each (or `fluxes`), sigma 80 km/s; good pixels without `gap` (Angstrom)"""
    velscale, ratio, fwhm = 25.0, 2, 1.5
    log_lam = np.arange(np.log(4750.0), np.log(5150.0), velscale / C)
    log_t = np.arange(log_lam[0] - 0.012, log_lam[-1] + 0.012, velscale / C / ratio)
    lam = np.exp(log_lam)
    lines = emi.prepare_emission_template(log_t, list(WAVES), WAVES, lambda w: 0.33, lambda w: fwhm, wl_offset=0.0,
                                          subtract_template_lsf=False)[0]
    noise = np.full(len(lam), 0.3)
    flux = np.random.default_rng(3).normal(0, noise)
    for name, wave in WAVES.items():
        width = np.hypot(fwhm / 2.3548, 80.0 * wave / C)
        flux += (fluxes or {}).get(name, 100.0) / np.sqrt(2 * np.pi) / width * np.exp(-0.5 * ((lam - wave) / width) ** 2)
    good = np.flatnonzero((lam < gap[0]) | (lam > gap[1]))
    setup = {"emi_moments": 2, "use_stellar_continuum": True, "fix_stellar_continuum": True, "sigma_min": 1.0, "z": 0.0}
    return velscale, ratio, log_lam, log_t, lines, flux, noise, good, setup


def _fit(which, gap, configs, tmp_path, fluxes=None, threshold=4.0):
    emi = pytest.importorskip("PyAPS.IFUExGalEMIPPXF")
    velscale, ratio, log_lam, log_t, lines, flux, noise, good, setup = _spectrum(emi, gap, fluxes)
    setup.update(aps_line_flux.switches(configs), aon_threshold=threshold)
    ties, start = {"tie_all": False, "a": ["Hb"], "b": ["O3"]}, np.array([0.0, 100.0])
    stars = np.ones((len(log_t), 1))
    if which == "IFU":
        out = emi.run_ppxf_emi("t", stars, lines, lines.copy(), flux, noise, velscale, start, good, 1e18, 2, -1, -1, ratio, 3, 1, 0,
                               setup, np.zeros(len(flux)), list(WAVES), ties, WAVES, np.exp(log_lam), np.exp(log_t), str(tmp_path),
                               False, ["a", "b"], 1.0)
    else:
        mos = pytest.importorskip("PyAPS.MOSExGalEMIPPXF")
        out = mos.run_ppxf_emi_mos(stars, lines, lines.copy(), flux, noise, velscale, good, 2, -1, -1, 0.0, start, ratio, 3, 1,
                                   log_lam, log_t, 0, setup, np.zeros(len(flux)), list(WAVES), ties, WAVES, ["a", "b"])
    return out[3], out[4], out[5]


@pytest.mark.parametrize("which", ["IFU", "MOS"])
def test_a_line_in_a_gap_is_nan_everywhere(which, tmp_path):
    fluxes, mc, formal = _fit(which, (4850.0, 4868.0), {}, tmp_path)                       # H-beta in the gap, [O III] not
    assert np.isnan(fluxes[0]) and fluxes[1] == pytest.approx(100.0, rel=0.05)
    for table in (mc, formal):
        for key, values in table.items():
            if key not in ("stellar", "emi", "emission_detected"):
                assert np.isnan(values[0]), key
                assert np.isfinite(values[1]), key
    fluxes = _fit(which, (4850.0, 4868.0), {"EMI_UNOBSERVED_NAN": 0}, tmp_path)[0]
    assert np.isfinite(fluxes[0])                                                          # the former behaviour


@pytest.mark.parametrize("which", ["IFU", "MOS"])
@pytest.mark.parametrize("gap", [(4700.0, 4710.0), (4860.3, 4862.3), (4864.0, 4880.0)])
def test_a_line_with_a_few_bad_pixels_stays(which, gap, tmp_path):
    fluxes = _fit(which, gap, {}, tmp_path)[0]
    assert fluxes == pytest.approx([100.0, 100.0], rel=0.08)


def test_observed_lines_rule():
    lam = np.exp(np.arange(np.log(4750.0), np.log(5150.0), 25.0 / C))
    lam_t = np.exp(np.arange(np.log(4700.0), np.log(5200.0), 12.5 / C))
    waves = [4861.3, 5006.8, 5300.0, np.nan]
    lines = np.array([np.exp(-0.5 * ((lam_t - w) / 0.64) ** 2) if np.isfinite(w) else 0 * lam_t for w in waves]).T

    def seen(gap, sigma=60.0, velocity=0.0):
        good = np.flatnonzero((lam < gap[0]) | (lam > gap[1]))
        return aps_line_flux.observed_lines(lines, lam_t, [velocity] * 4, [sigma] * 4, lam, good, waves).tolist()

    assert seen((0, 0)) == [True, True, False, False]                                      # beyond the end; no wavelength
    assert seen((4855.0, 4868.0)) == [False, True, False, False]
    assert seen((4855.0, 4868.0), sigma=400.0)[0] is False                                 # a wing alone, however wide the fit
    assert seen((4862.0, 4880.0))[0] is True and seen((4859.5, 4880.0))[0] is False        # edge beside and before the centre
    assert seen((4862.0, 4880.0), velocity=300.0)[0] is False                              # the fitted centre counts
    good = np.array([np.argmin(abs(lam - 4861.3)) + 2, 600])                               # one pixel beside the centre: too little
    assert not aps_line_flux.observed_lines(lines, lam_t, [0.] * 4, [60.] * 4, lam, good, waves)[0]


HA, N2A, N2B = "Halpha_6562.80", "[NII]_6547.96", "[NII]_6583.34"
LINES = {"Hbeta_4861.32": 4861.32, "[OIII]_4958.83": 4958.83, "[OIII]_5006.77": 5006.77, N2A: 6547.96, HA: 6562.80, N2B: 6583.34,
         "[SII]_6716.31": 6716.31, "[SII]_6730.68": 6730.68}


def _reported(masked=(), zero=(), sigma=60.0, fitted=None):
    names = [n for n in LINES if fitted is None or n in fitted]
    seen = aps_line_flux.lines_with_partners([n not in masked for n in names], names, [0.0 if n in zero else 1.0 for n in names],
                                             [sigma] * len(names), LINES)
    return {n for n, s in zip(names, seen) if s}


def test_a_line_whose_partner_is_missing_is_not_reported():
    everything = set(LINES)
    assert _reported() == everything
    assert _reported(masked=[HA, N2B]) == everything - {HA, N2A, N2B}                      # the end of HR at z = 0.026 less 50 A
    assert _reported(masked=[HA]) == everything - {HA, N2A, N2B}
    assert _reported(masked=[N2B]) == everything - {N2A, N2B}                              # H-alpha stands alone
    assert _reported(masked=[N2A]) == everything - {N2A}                                   # and so does the stronger line
    assert _reported(masked=["[OIII]_5006.77"]) == everything - {"[OIII]_4958.83", "[OIII]_5006.77"}
    assert _reported(masked=["[OIII]_4958.83"]) == everything - {"[OIII]_4958.83"}
    assert _reported(masked=["[SII]_6716.31"]) == everything - {"[SII]_6716.31", "[SII]_6730.68"}
    assert _reported(fitted=[N2A, "Hbeta_4861.32"]) == {"Hbeta_4861.32"}                   # partner beyond the templates
    assert aps_line_flux.lines_with_partners([True], [N2A], [1.0], [60.0], {N2A: 6547.96}).tolist() == [True]   # not in the line list


def test_wide_nii_lines_that_took_the_flux_of_halpha_are_not_reported():
    assert _reported(zero=[HA], sigma=350.0) == set(LINES) - {N2A, N2B}
    assert _reported(zero=[HA], sigma=60.0) == set(LINES)                                  # narrow: H-alpha really is zero
    assert _reported(zero=["[SII]_6716.31", "[OIII]_4958.83"], sigma=350.0) == set(LINES)  # noise, not a failed fit


def test_the_weaker_line_of_a_doublet_needs_flux_in_the_stronger_one():
    assert _reported(zero=[N2B], sigma=1.0) == set(LINES) - {N2A}
    assert _reported(zero=["[OIII]_5006.77"]) == set(LINES) - {"[OIII]_4958.83"}


def test_names_and_values_of_a_target_stay_together():
    mos = pytest.importorskip("PyAPS.MOSExGalEMIPPXF")
    npix = 5
    names = {0: ["Hb", "O3"], 1: ["O3"], 2: ["Ha", "N2", "S2"]}

    def result(i):
        return (i, {"emi": np.array([i])}, np.full(npix, i), np.full(npix, i), np.full(len(names[i]), 10.0 * i), {"id": i},
                {"id": i}, np.arange(i + 1), {"APS_ID": 100 + i}, names[i])

    out = mos.collect_emi_results([result(i) for i in (2, 0, 1)], npix)                    # the order of finishing
    fit, model, fluxes, mc, formal, good, meta, line_names = out
    assert line_names == [names[i] for i in range(3)]
    assert [len(f) for f in fluxes] == [len(n) for n in line_names]
    assert [m["APS_ID"] for m in meta] == [100, 101, 102] and [m["id"] for m in mc] == [0, 1, 2] == [m["id"] for m in formal]
    assert model[:, 0].tolist() == [0, 1, 2] and good[1].tolist() == [0, 1, -1, -1, -1]
    assert [f["emi"][0] for f in fit] == [0, 1, 2]


def test_a_failed_worker_returns_as_many_items_as_a_good_one(monkeypatch):
    mos = pytest.importorskip("PyAPS.MOSExGalEMIPPXF")
    import queue

    def fail(*args):
        raise RuntimeError("no fit")

    monkeypatch.setattr(mos, "workerPPXF_emi_serial", fail)
    info = np.array([(0, 7, "t", "c", 0.1, 0.0)], dtype=[("BIN_ID", int), ("APS_ID", int), ("TARGID", "U9"), ("CNAME", "U9"),
                                                         ("Z", float), ("ZERR", float)])
    todo, done = queue.Queue(), queue.Queue()
    todo.put(("", "", "", np.zeros(4), np.zeros(4), np.ones(4), {"MOM": 4}, info, 25.0, None, 1e18, 0, 1, 0, {}, None, None, ["Hb"],
              {}, {}, "", False, []))
    todo.put("STOP")
    mos.workerPPXF_emi_mos(todo, done)
    out = mos.collect_emi_results([done.get()], 4)
    assert out[-1] == [[]] and np.isnan(out[1]).all()


@pytest.mark.parametrize("value, on", [(1, True), (0, False), ("1", True), ("0", False), ("True", True), ("False", False),
                                       ("false", False), (True, True), (False, False), (1.0, True)])
def test_a_switch_is_read_the_same_way_everywhere(value, on):
    assert aps_line_flux.switch_on({"X": value}, "X") is on
    prepare = pytest.importorskip("PyAPS.MOSExGalPrepare")
    assert prepare.lsf_rest_frame({"LSF_REST_FRAME": value}) is on
    assert aps_line_flux.switches({"EMI_FLUX_ABSOLUTE": value})["flux_absolute"] is on
    pixels = np.arange(400)
    kept = aps_line_flux.continuum_pixels(pixels, np.linspace(4700, 5100, 400), configs={"EMI_MASK_STELLAR_FIT": value})
    assert (len(kept) < 400) is on


def test_headers_say_which_corrections_were_on():
    prepare = pytest.importorskip("PyAPS.ExGalPrepare")
    header = fits.Header()
    prepare.write_ebmv_header(header, {"EMI_FLUX_ABSOLUTE": "False", "LSF_REST_FRAME": 0})
    assert header["LINEREV"] == 2 and header["SWFLXABS"] == 0 and header["SWLSFRST"] == 0
    assert all(header[key] == 1 for key in ("SWPPXMSK", "SWCNTMSK", "SWLSFFUL", "SWMCLINE", "SWSCLGRP", "SWUNOBSN"))
    meta = {}
    aps_line_flux.write_switches(meta, None, stars=True)
    assert meta["SWRVSLSF"][0] == 1 and meta["SWFERLSF"][0] == 1 and "SWFLXABS" not in meta
    assert all(len(comment) <= 47 for _, comment in [*aps_line_flux.SWITCHES.values(), *aps_line_flux.STAR_SWITCHES.values()])


@pytest.mark.parametrize("which", ["IFU", "MOS"])
def test_only_detected_lines_are_subtracted(which, tmp_path):
    """The spectrum of the line strengths is less the lines of amplitude/noise at or above aon_threshold, and no others"""
    emi = pytest.importorskip("PyAPS.IFUExGalEMIPPXF")
    velscale, ratio, log_lam, log_t, lines, flux, noise, good, setup = _spectrum(emi, (0.0, 1.0), {"Hb": 3.0, "O3": 100.0})
    lam = np.exp(log_lam)

    def model(threshold):
        fluxes, mc, _ = _fit(which, (0.0, 1.0), {}, tmp_path, {"Hb": 3.0, "O3": 100.0}, threshold)
        return mc["emission_detected"], mc["aon"], fluxes

    detected, aon, fluxes = model(4.0)
    assert 0 < aon[0] < 4.0 < aon[1]
    near_hb, near_o3 = np.abs(lam - WAVES["Hb"]) < 20, np.abs(lam - WAVES["O3"]) < 20
    assert (np.abs(detected[near_hb]) < 1e-9).all()                                             # fitted, not detected: stays
    step = np.gradient(lam)
    assert (detected * step)[near_o3].sum() == pytest.approx(fluxes[1], rel=0.01)
    everything = model(0.0)[0]
    assert (everything * step)[near_hb].sum() == pytest.approx(fluxes[0], rel=0.01)
    assert model(aon[1] + 1.0)[0].any() == False                                           # noqa: E712
    clean = aps_line_flux.subtract_detected(np.array([flux, flux]), np.array([everything, everything]),
                                            [{"emission_detected": detected}, {}])
    assert np.allclose(clean[0], flux - detected) and np.allclose(clean[1], flux - everything)


def test_the_threshold_comes_from_the_line_list():
    assert aps_line_flux.aon_threshold({"measurement_settings": {"aon_threshold": 3}}) == 3.0
    assert aps_line_flux.aon_threshold({}) == aps_line_flux.aon_threshold(None) == 4.0
    assert not aps_line_flux.detected_emission(np.ones((5, 2)), [1.0, 1.0], [np.nan, 1.0], np.arange(5), 4.0, ["a", "b"]).any()
    model = aps_line_flux.detected_emission(np.ones((5, 3)), [9.0, 2.0, 3.0], [4.0, 1.0], np.arange(4), 4.0, ["a", "b"])
    assert model.tolist() == [2.0, 2.0, 2.0, 2.0, 0.0]


def test_with_hbeta_the_other_balmer_lines_are_subtracted_too():
    names = ["H8_3888.90", "HeI_3887.90", "He_3970.07", "Hd_4101.73", "Hg_4340.46", "HeII_4685.74", "Hbeta_4861.32", "[OIII]_5006.77", "Halpha_6562.80"]
    weak = np.array([1.0, 1.0, 0.0, np.nan, 2.0, 1.0, 5.0, 3.0, 3.9])
    take = lambda aon, threshold=4.0: [n for n, yes in zip(names, aps_line_flux.lines_to_subtract(aon, names, threshold)) if yes]  # noqa: E731
    assert take(weak) == ["H8_3888.90", "He_3970.07", "Hg_4340.46", "Hbeta_4861.32", "Halpha_6562.80"]    # H-delta: not observed
    for hbeta in (3.9, np.nan):                                                                            # without H-beta each line alone
        aon = np.array([1.0, 1.0, 0.0, 1.0, 2.0, 1.0, hbeta, 6.0, 50.0])
        assert take(aon) == ["[OIII]_5006.77", "Halpha_6562.80"]
    model = aps_line_flux.detected_emission(np.eye(9), np.ones(9), weak, np.arange(9), 4.0, names)
    assert model.tolist() == [1, 0, 1, 0, 1, 0, 1, 0, 1]


def test_every_balmer_line_of_the_line_list_is_known():
    import importlib.util
    from importlib.machinery import SourceFileLoader
    from pathlib import Path
    path = str(Path(__file__).parents[1] / "configs/ExGal_configs/ppxf-emission-lines.yaml")
    loader = SourceFileLoader("line_list", path)
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("line_list", loader))
    exec(loader.get_source("line_list"), module.__dict__)
    balmer = [n for n in module.emission_lines if aps_line_flux._BALMER.match(n)]
    assert balmer == ["H10_3797.92", "H9_3835.91", "H8_3888.90", "He_3970.07", "Hd_4101.73", "Hg_4340.46", "Hbeta_4861.32", "Halpha_6562.80"]


@pytest.mark.parametrize("which", ["IFU", "MOS"])
def test_a_weak_balmer_line_follows_hbeta_in_the_fit(which, tmp_path, monkeypatch):
    """The fit gives the names of its lines to the rule: here [O III] plays H-gamma, below the threshold beside a clear H-beta"""
    emi = pytest.importorskip("PyAPS.IFUExGalEMIPPXF")
    monkeypatch.setattr(aps_line_flux, "_BALMER", aps_line_flux.re.compile("Hb|O3"))
    lam = np.exp(_spectrum(emi, (0.0, 1.0))[2])
    near = np.abs(lam - WAVES["O3"]) < 20
    fluxes, mc, _ = _fit(which, (0.0, 1.0), {}, tmp_path, {"Hb": 100.0, "O3": 3.0})
    assert mc["aon"][1] < 4.0 < mc["aon"][0]
    assert (mc["emission_detected"] * np.gradient(lam))[near].sum() == pytest.approx(fluxes[1], rel=0.01)
