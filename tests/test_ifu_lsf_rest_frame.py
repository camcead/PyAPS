"""The line-spread function handed to the rest-frame fits of IFU_ExGal, and the width of the emission-line templates."""
import numpy as np
import pytest

from PyAPS.aps_ifu_spaxel_contrib import bucket_lsf_for_voronoi_bins
from PyAPS.aps_utils import apply_redshift_to_fwhm_corrected


def _curve(wave):
    """FWHM against observed wavelength, as the calibration curves"""
    wave = np.atleast_1d(np.asarray(wave, float))
    out = 1.5 + 2.0e-4 * (wave - 4000.0)
    return out if len(wave) > 1 else float(out[0])


@pytest.mark.parametrize("z", [0.0, 0.05, 0.4])
def test_a_line_keeps_its_observed_width(z):
    f = apply_redshift_to_fwhm_corrected(_curve, z, rest_wavelengths=True)
    rest = np.array([4000.0, 4861.3, 6000.0])
    # an unresolved line at rest * (1 + z) has the width of the curve there; in the rest frame it is 1 + z narrower
    assert np.allclose(f(rest), _curve(rest * (1 + z)) / (1 + z))
    assert f(5000.0) == pytest.approx(_curve(5000.0 * (1 + z)) / (1 + z))


def test_the_default_of_the_shared_function_is_unchanged():
    rest = np.array([4000.0, 5000.0])
    assert np.allclose(apply_redshift_to_fwhm_corrected(_curve, 0.4)(rest), _curve(rest) / 1.4)


def test_bins_and_the_one_curve_agree_in_the_rest_frame():
    z, rest = 0.1, np.linspace(3600.0, 8600.0, 500)
    one = apply_redshift_to_fwhm_corrected(_curve, z, rest_wavelengths=True)
    funcs = {i: apply_redshift_to_fwhm_corrected(_curve, z, rest_wavelengths=True) for i in range(6)}
    bucket, curves = bucket_lsf_for_voronoi_bins(funcs, {i: 1.0 for i in range(6)}, {i: i // 3 for i in range(6)}, 2, rest)
    for b in bucket:
        assert np.allclose(curves[b](rest), one(rest))


def test_emission_lines_carry_the_full_data_width():
    emi = pytest.importorskip("PyAPS.IFUExGalEMIPPXF")
    log_lam = np.arange(np.log(6400.0), np.log(6700.0), 5e-6)
    data, template = (lambda w: 0.7), (lambda w: 0.33)
    wave = np.exp(log_lam)

    def fwhm(subtract):
        line = emi.prepare_emission_template(log_lam, ["Ha"], {"Ha": 6562.8}, template, data, wl_offset=0.0,
                                             subtract_template_lsf=subtract)[0].ravel()
        above = wave[line >= 0.5 * line.max()]
        return above[-1] - above[0]

    assert fwhm(False) == pytest.approx(0.7, abs=0.08)
    assert fwhm(True) == pytest.approx(np.sqrt(0.7 ** 2 - 0.33 ** 2), abs=0.08)


def test_the_fibres_are_where_the_cube_has_them(tmp_path, monkeypatch):
    from astropy.table import Table
    from PyAPS.aps_ifu_spaxel_contrib import read_fibtable_positions
    path = str(tmp_path / "single.fit")
    table = Table({"Nspec": [1, 2], "TARGRA": [10.0, 10.1], "TARGDEC": [5.0, 5.1], "FIBRERA": [10.001, 10.101],
                   "FIBREDEC": [5.001, 5.101], "STATUS": ["A", "A"], "TARGUSE": ["T", "T"]})
    table.meta["EXTNAME"] = "FIBTABLE"
    table.write(path, format="fits")
    monkeypatch.delenv("APS_LSF_FIBRE_POSITION", raising=False)
    assert np.allclose(read_fibtable_positions(path)[1], [10.001, 10.101])
    monkeypatch.setenv("APS_LSF_FIBRE_POSITION", "TARG")
    assert np.allclose(read_fibtable_positions(path)[1], [10.0, 10.1])
    monkeypatch.delenv("APS_LSF_FIBRE_POSITION")
    table.remove_columns(["FIBRERA", "FIBREDEC"])
    table.write(path, format="fits", overwrite=True)
    assert np.allclose(read_fibtable_positions(path)[2], [5.0, 5.1])


def test_the_line_templates_of_every_group_are_scaled_once():
    emi = pytest.importorskip("PyAPS.IFUExGalEMIPPXF")

    def groups():
        a = {g: np.full((4, 2), 1.0 + g) for g in range(3)}
        return a, {g: x.copy() for g, x in a.items()}

    by, un = groups()
    emi.scale_line_templates(5.0, by[0], un[0], by, un)
    for g in range(3):
        assert np.allclose(by[g], 5.0 * (1.0 + g)) and np.allclose(un[g], 5.0 * (1.0 + g))
    by, un = groups()
    emi.scale_line_templates(5.0, by[0], un[0], by, un, all_groups=False)
    assert np.allclose(by[0], 5.0) and np.allclose(by[1], 2.0)
    one = np.ones((4, 2))
    emi.scale_line_templates(5.0, one, one.copy())
    assert np.allclose(one, 5.0)


@pytest.mark.parametrize("sigma", [30.0, 60.0])
def test_a_line_narrower_than_half_the_stellar_dispersion_is_measured(sigma, tmp_path):
    """One synthetic H-alpha line, instrumental FWHM 2.5 A, in a galaxy of stellar dispersion 200 km/s"""
    emi = pytest.importorskip("PyAPS.IFUExGalEMIPPXF")
    c, velscale, ratio, lam0, fwhm = 299792.458, 25.0, 2, 6562.8, 2.5
    log_lam = np.arange(np.log(6300.0), np.log(6800.0), velscale / c)
    log_t = np.arange(log_lam[0] - 0.012, log_lam[-1] + 0.012, velscale / c / ratio)
    lam = np.exp(log_lam)
    line = emi.prepare_emission_template(log_t, ["Ha"], {"Ha": lam0}, lambda w: 0.33, lambda w: fwhm, wl_offset=0.0,
                                         subtract_template_lsf=False)[0]
    width = np.hypot(fwhm / 2.3548, sigma * lam0 / c)
    flux = np.exp(-0.5 * ((lam - lam0) / width) ** 2)
    noise = np.full(len(lam), 0.01)
    flux = flux + np.random.default_rng(2).normal(0, noise)
    setup = {"emi_moments": 2, "use_stellar_continuum": True, "fix_stellar_continuum": True, "sigma_min": 1.0}
    out = emi.run_ppxf_emi("t", np.ones((len(log_t), 1)), line, line.copy(), flux, noise, velscale, np.array([0.0, 200.0]),
                           np.arange(len(lam)), 1e18, 2, -1, -1, ratio, 0, 1, 0, setup, np.zeros(len(lam)), ["Ha"],
                           {"tie_all": True}, {"Ha": lam0}, lam, np.exp(log_t), str(tmp_path), False, None, 1.0)
    assert out[0]["emi"][1] == pytest.approx(sigma, abs=5.0)
