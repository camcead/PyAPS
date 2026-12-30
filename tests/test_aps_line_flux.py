"""Line fluxes, peaks and their errors from pPXF template weights (IFU and MOS emission-line fits), and the MOS curves."""
import numpy as np
import pytest

from PyAPS import aps_line_flux

C, LAM0, INST = 299792.458, 6562.8, 2.5


def _grid(ratio=2, velscale=25.0):
    log_lam = np.arange(np.log(6300.0), np.log(6800.0), velscale / C)
    log_t = np.arange(log_lam[0] - 0.012, log_lam[-1] + 0.012, velscale / C / ratio)
    return velscale, np.exp(log_lam), log_t


@pytest.mark.parametrize("scale", [1.0, 35.0])
def test_scales_do_not_depend_on_the_template_scaling(scale):
    lam = np.exp(_grid()[2])
    own, sigma = INST / 2.3548, 60.0
    line = scale * np.exp(-0.5 * ((lam - LAM0) / own) ** 2)[:, None]
    to_flux, to_peak = aps_line_flux.line_scales(line, lam, [sigma], z=0.5)
    area = scale * np.sqrt(2 * np.pi) * own
    seen = np.hypot(own, sigma * LAM0 / C)
    assert to_flux[0] == pytest.approx(1.5 * area, rel=2e-3)
    assert to_peak[0] == pytest.approx(area / np.sqrt(2 * np.pi) / seen, rel=5e-3)


def test_unit_and_switches():
    assert aps_line_flux.line_unit("1.0e-18 erg/(s cm**2 Angstrom)") == "1.0e-18 erg/(s cm**2)"
    assert aps_line_flux.line_unit("count") == "count Angstrom"
    assert aps_line_flux.switches({}) == {"flux_absolute": True, "mc_lines": True, "unobserved_nan": True, "sigma_min": 1.0}
    assert aps_line_flux.switches({"EMI_LSF_FULL": 0, "EMI_FLUX_ABSOLUTE": 0, "EMI_MC_LINES": 0, "EMI_UNOBSERVED_NAN": 0}) == {
        "flux_absolute": False, "mc_lines": False, "unobserved_nan": False}


def test_noise_outside_the_spectrum_is_nan():
    lam = np.arange(5000.0, 5100.0)
    assert np.isnan(aps_line_flux.noise_at(lam, np.ones(100), 6000.0))
    assert aps_line_flux.noise_at(lam, np.ones(100), 5050.2) == 1.0


def _fit(mode, scale, tmp_path, z=0.3, flux=100.0, sigma=60.0, noise=0.2, seed=1):
    ratio = 2 if mode == "IFU" else 1
    velscale, lam, log_t = _grid(ratio)
    ifu = pytest.importorskip("PyAPS.IFUExGalEMIPPXF")
    line = scale * ifu.prepare_emission_template(log_t, ["Ha"], {"Ha": LAM0}, lambda w: 0.33, lambda w: INST, wl_offset=0.0,
                                                 subtract_template_lsf=False)[0]
    width = np.hypot(INST / 2.3548, sigma * LAM0 / C)
    peak = flux / (1 + z) / np.sqrt(2 * np.pi) / width
    stars, error = np.full(len(lam), 5.0), np.full(len(lam), noise)
    data = stars + peak * np.exp(-0.5 * ((lam - LAM0) / width) ** 2) + np.random.default_rng(seed).normal(0, error)
    setup = dict({"emi_moments": 2, "use_stellar_continuum": True, "fix_stellar_continuum": True, "z": z},
                 **aps_line_flux.switches({}))
    start, good, stellar = np.array([0.0, 100.0]), np.arange(len(lam)), np.ones((len(log_t), 1))
    if mode == "IFU":
        out = ifu.run_ppxf_emi("t", stellar, line, line.copy(), data, error, velscale, start, good, 1e18, 2, -1, -1, ratio, 20, 1,
                               0, setup, stars, ["Ha"], {"tie_all": True}, {"Ha": LAM0}, lam, np.exp(log_t), str(tmp_path), False,
                               None, scale)
        flux_out, mc, formal = out[3], out[4], out[5]
    else:
        mos = pytest.importorskip("PyAPS.MOSExGalEMIPPXF")
        out = mos.run_ppxf_emi_mos(stellar, line, line.copy(), data, error, velscale, good, 2, -1, -1, 0.0, start, ratio, 20, 1,
                                   np.log(lam), log_t, 0, setup, stars, ["Ha"], {"tie_all": True}, {"Ha": LAM0}, None,
                                   scaling_factor=scale)
        flux_out, mc, formal = out[3], out[4], out[5]
    return flux_out[0], mc, formal, peak, width


@pytest.mark.parametrize("mode", ["IFU", "MOS"])
@pytest.mark.parametrize("scale", [1.0, 35.0])
def test_injected_line(mode, scale, tmp_path):
    flux, mc, formal, peak, width = _fit(mode, scale, tmp_path)
    assert flux == pytest.approx(100.0, rel=0.03)                   # observed flux: integral over observed wavelength
    assert mc["amplitudes"][0] == pytest.approx(peak, rel=0.03)
    assert mc["aon"][0] == pytest.approx(peak / 0.2, rel=0.03)
    assert mc["line_sigmas"][0] == pytest.approx(60.0, abs=4.0)
    # error of the flux of a Gaussian of known width: noise * sqrt(2 sqrt(pi) width * pixel), times 1 + z
    pixel = LAM0 * 25.0 / C
    expected = 1.3 * 0.2 * np.sqrt(2 * np.sqrt(np.pi) * width * pixel)
    assert formal["fluxes"][0] == pytest.approx(expected, rel=0.15)
    assert mc["fluxes"][0] == pytest.approx(expected, rel=0.6)


def test_mos_line_limit():
    mos = pytest.importorskip("PyAPS.MOSExGalEMIPPXF")
    assert mos.get_emi_bounds([0.0, 200.0], stellar_present=True)[1][0] == 100.0
    assert mos.get_emi_bounds([0.0, 200.0], stellar_present=True, sigma_min=1.0)[1][0] == 1.0


def test_mos_curve_switch():
    prepare = pytest.importorskip("PyAPS.MOSExGalPrepare")
    assert prepare.lsf_rest_frame({}) and not prepare.lsf_rest_frame({"LSF_REST_FRAME": 0})


def test_mos_stellar_refit_uses_each_targets_curve(monkeypatch):
    mos = pytest.importorskip("PyAPS.MOSExGalEMIPPXF")
    curves = np.empty(2, dtype=object)
    curves[:] = [lambda w: 1.0 + 0.0 * w, lambda w: w / 2000.0]
    seen = {}
    monkeypatch.setattr(mos.MOSExGalPrepare, "load_lsf_data", lambda configs: {"aps_id": np.array([7, 9]), "lsf": curves})

    def library(module, directory, configs, lmin, lmax, velscale, ratio, data, templates):
        seen["fwhm"] = data(np.array([4000.0, 5000.0]))
        return ("T", None, None, None)

    monkeypatch.setattr(mos.MOSExGalPrepare, "prepareSpectralTemplateLibrary", library)
    recipe = dict(templates_dir="", lmin=1, lmax=2, velscale=25.0, velscale_ratio=1, LSF_Templates=None)
    assert mos.stellar_templates_for_target(recipe, {}, 9, 0.25) == "T"
    assert np.allclose(seen["fwhm"], np.array([5000.0, 6250.0]) / 2000.0 / 1.25)


def test_strong_lines_are_kept_out_of_the_continuum_fit():
    lam = np.exp(np.arange(np.log(4700.0), np.log(5100.0), 1e-4))
    good = np.arange(10, len(lam))
    kept = aps_line_flux.continuum_pixels(good, lam, velocity=100.0)
    shifted = 4861.3 * np.exp(100.0 / aps_line_flux.C_KMS)
    speed = np.abs(np.log(lam[kept] / shifted)) * aps_line_flux.C_KMS
    assert speed.min() > 800.0 and speed.min() < 840.0
    assert set(kept) < set(good)
    assert np.array_equal(aps_line_flux.continuum_pixels(good, lam, configs={'EMI_MASK_STELLAR_FIT': 0}), good)
    near = np.flatnonzero(np.abs(lam - 4861.3) < 15.0)                        # nothing else left: no mask
    assert np.array_equal(aps_line_flux.continuum_pixels(near, lam), near)
    assert len(aps_line_flux.continuum_pixels(good, lam, configs={}, key='PPXF_MASK_EMISSION')) < len(good)
    assert np.array_equal(aps_line_flux.continuum_pixels(good, lam, configs={'PPXF_MASK_EMISSION': 0}, key='PPXF_MASK_EMISSION'), good)


def test_line_mask_leaves_sodium_whole():
    lam = np.exp(np.arange(np.log(5700.0), np.log(6100.0), 1e-4))
    out = np.setdiff1d(np.arange(len(lam)), aps_line_flux.continuum_pixels(np.arange(len(lam)), lam))
    assert lam[out].min() < 5870.0 and 5881.0 < lam[out].max() < 5884.0          # He I 5876 yes, Na D 5890 + 5896 no
    kinematics = aps_line_flux.continuum_pixels(np.arange(len(lam)), lam, key='PPXF_MASK_EMISSION', lines=aps_line_flux.KINEMATIC_LINES)
    assert len(kinematics) == len(lam)
