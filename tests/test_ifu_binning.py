"""Voronoi bins of cube spaxels are built on the S/N that allows for shared fibres."""
import numpy as np
import pytest
from astropy.io import fits
from scipy import ndimage

from PyAPS import ExGalPrepare, aps_cube_corrections as cc


def cube_file(path, nx=40, ny=36):
    header = fits.Header()
    for key, value in (("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", 150.0), ("CRVAL2", 30.0),
                       ("CD1_1", -0.5 / 3600), ("CD2_2", 0.5 / 3600)):
        header[key] = value
    primary = fits.Header([("OBSMODE", "LIFU"), ("CASUVERS", "0.95")])
    fits.HDUList([fits.PrimaryHDU(header=primary),
                  fits.ImageHDU(np.zeros((2, ny, nx), "f4"), header)]).writeto(path)
    return str(path)


def test_eta_by_size_follows_the_factor_of_compact_bins(tmp_path):
    """A cube without its single exposures takes the table: the curve returns it at every size."""
    factor = cc.eta_by_size(cube_file(tmp_path / "c.fit"), np.arange(1, 40 * 36 + 1))
    table = dict(cc.ETA_TABLE)
    for n in (1, 2, 8):
        assert factor(n) == pytest.approx(table[n], rel=1e-6)
    sizes = np.array([1, 3, 10, 100, 1000, 5000])
    assert np.all(np.diff(factor(sizes)) >= 0)
    assert factor(5000) == factor(1024)                     # no extrapolation beyond the largest size


def test_a_field_smaller_than_the_sizes(tmp_path):
    factor = cc.eta_by_size(cube_file(tmp_path / "c.fit"), np.arange(1, 6))
    assert factor(1) == pytest.approx(1.0) and factor(100) == factor(4)


@pytest.mark.parametrize("bright, target", [(2, 7.5), (11.2, 7.5), (11.3, 15), (17.4, 15), (17.6, 20), (24.9, 20), (25.1, 30), (400, 30)])
def test_the_automatic_target_is_the_nearest_of_the_list(bright, target):
    configs = {"TARGET_SNR": "None", "TARGET_SNR_GAL": None}
    for key in configs:
        ExGalPrepare.set_target_snr(configs, np.full(50, float(bright)), key)
        assert configs[key] == target


def test_a_configured_target_is_used_as_it_is():
    configs = {"TARGET_SNR": 12.0, "TARGET_SNR_SCALE": 0.375}          # the scale of an older settings file has no effect
    ExGalPrepare.set_target_snr(configs, np.full(50, 100.0))
    assert configs["TARGET_SNR"] == 12.0


def test_no_settings_file_scales_the_target():
    import json
    import pathlib
    for path in (pathlib.Path(__file__).parents[1] / "configs" / "ExGal_configs").glob("[LM]IFU*.json"):
        settings = json.loads(path.read_text())
        assert "TARGET_SNR_SCALE" not in settings and settings["TARGET_SNR"] == "None", path.name


def test_setup_keeps_the_target_and_counts_raw_spaxels(tmp_path, monkeypatch):
    monkeypatch.delenv("APS_BIN_COVARIANCE", raising=False)
    cube = cube_file(tmp_path / "c.fit")
    configs = {"TARGET_SNR": 30.0, "TARGET_SNR_SCALE": 0.5}
    shared = ExGalPrepare.bin_snr_setup(configs, [cube], [[1, 2], [3, 4, 5], [], [41]])
    assert configs["TARGET_SNR"] == 30.0
    assert list(shared["n_raw"]) == [2, 3, 0, 1] and callable(shared["eta_of_n"])
    configs = {"TARGET_SNR": "20"}
    assert ExGalPrepare.bin_snr_setup(configs, [cube], [1, 2, 3]) and configs["TARGET_SNR"] == "20"


def test_the_automatic_target_is_chosen_from_the_real_sn(tmp_path, monkeypatch):
    """bins and elements are judged by the same S/N: elements of 4 spaxels that share fibres have less than the quadrature sum"""
    monkeypatch.delenv("APS_BIN_COVARIANCE", raising=False)
    cube = cube_file(tmp_path / "c.fit")
    groups = [[i, i + 1, i + 40, i + 41] for i in range(1, 39, 2)]
    configs, snr = {"TARGET_SNR": "None"}, np.full(len(groups), 12.0)
    shared = ExGalPrepare.bin_snr_setup(configs, [cube], groups, snr=snr)
    assert shared["eta_of_n"](4) > 1.1 and configs["TARGET_SNR"] == 7.5
    configs = {"TARGET_SNR": 12.0}
    assert ExGalPrepare.bin_snr_setup(configs, [cube], groups, snr=snr) and configs["TARGET_SNR"] == 12.0
    monkeypatch.setenv("APS_BIN_COVARIANCE", "0")
    configs = {"TARGET_SNR": "None"}
    assert ExGalPrepare.bin_snr_setup(configs, [cube], groups, snr=snr) == {} and configs["TARGET_SNR"] == 15


@pytest.mark.parametrize("target", ["None", None, 0.0])
def test_setup_leaves_a_configuration_without_target_alone(tmp_path, target):
    configs = {"TARGET_SNR_GAL": target}
    assert ExGalPrepare.bin_snr_setup(configs, ["unused"], [1, 2], "TARGET_SNR_GAL") == {}
    assert configs["TARGET_SNR_GAL"] == target


def test_setup_is_off_with_the_covariance_switch(monkeypatch):
    monkeypatch.setenv("APS_BIN_COVARIANCE", "0")
    configs = {"TARGET_SNR": 30.0}
    assert ExGalPrepare.bin_snr_setup(configs, ["unused"], [1, 2]) == {}
    assert configs["TARGET_SNR"] == 30.0


def test_sn_func_divides_by_the_factor_of_the_raw_count():
    signal, noise = np.ones(6), np.ones(6)
    index = np.arange(4)
    plain = ExGalPrepare.sn_func(index, signal=signal, noise=noise)
    assert plain == pytest.approx(2.0)
    n_raw = np.array([2, 2, 3, 3, 1, 1])
    real = ExGalPrepare.sn_func(index, signal=signal, noise=noise, covar_vor=0.5,
                                eta_of_n=lambda n: n / 10.0, n_raw=n_raw)
    assert real == pytest.approx(2.0 / 1.0)                 # 10 raw spaxels, covar_vor not applied on top


def make_bins(tmp_path, name, target, **shared):
    ny = nx = 40
    y, x = (v.ravel().astype(float) for v in np.mgrid[:ny, :nx])
    n = x.size
    blank = np.zeros(n)
    configs = {"VORONOI": 1, "MIN_SNR": 0.0, "TARGET_SNR": target, "COVAR_VOR": 0.0,
               "CONFIG_FILE": "test", "infiles": []}
    out = tmp_path / name
    out.mkdir()
    bins = ExGalPrepare.define_voronoi_bins(
        1, np.arange(n) + 1, np.array(["t"] * n), np.array(["c"] * n), x, y, blank, blank,
        np.zeros(n, int), blank, blank, np.ones(n), np.ones(n), 1.0, np.ones(n), target, 0.0,
        np.arange(n), np.array([], int), "x", str(out) + "/", configs, **shared)
    table = fits.getdata(out / "x_table.fits", 1)
    return np.bincount(bins.astype(int)), table


def test_bins_reach_the_target_in_real_signal_to_noise(tmp_path):
    pytest.importorskip("powerbin")
    plain, _ = make_bins(tmp_path, "plain", 5.0)
    shared, table = make_bins(tmp_path, "shared", 5.0, eta_of_n=lambda n: np.full(np.shape(n), 2.0),
                              n_raw=np.ones(1600, int))
    assert np.median(plain) == pytest.approx(25, rel=0.25)          # S/N = sqrt(n)
    assert np.median(shared) == pytest.approx(100, rel=0.25)        # S/N = sqrt(n) / 2
    # the table keeps the quadrature-sum S/N, which bin_error_correction then divides
    for b in np.unique(table["BIN_ID"]):
        member = table["BIN_ID"] == b
        assert table["SNRBIN"][member][0] == pytest.approx(np.sqrt(member.sum()), rel=1e-6)


def test_a_patch_below_the_target_is_one_bin(tmp_path):
    pytest.importorskip("powerbin")
    bins, table = make_bins(tmp_path, "faint", 100.0)              # all 1600 spaxels give S/N 40
    assert list(bins) == [1600]
    assert table["SNRBIN"][0] == pytest.approx(40.0, rel=1e-6)
    shared, _ = make_bins(tmp_path, "faint2", 30.0, eta_of_n=lambda n: np.full(np.shape(n), 2.0),
                          n_raw=np.ones(1600, int))                # with shared fibres: S/N 20
    assert list(shared) == [1600]


def test_a_failed_regularisation_keeps_the_accretion_bins():
    calls = []

    class Fake:
        @staticmethod
        def PowerBin(xy, capacity_spec, regul=True, **kwargs):
            calls.append((regul, kwargs["target_capacity"]))
            if regul:
                raise ValueError("data must be finite, check for nan or inf values")
            return "bins"

    assert ExGalPrepare._powerbin(Fake, None, None, 25.0, 1.0) == "bins"
    assert calls == [(True, 25.0), (False, 25.0)]                  # the target is not lowered


def test_other_binning_errors_are_not_hidden():
    class Fake:
        @staticmethod
        def PowerBin(xy, capacity_spec, **kwargs):
            raise ValueError("something else")

    with pytest.raises(ValueError, match="something else"):
        ExGalPrepare._powerbin(Fake, None, None, 25.0, 1.0)


def test_a_bin_number_without_members_is_closed_up(tmp_path, monkeypatch):
    class Bins:
        def __init__(self, xy, capacity_spec, **kwargs):
            half = len(xy) // 2
            self.bin_num = np.where(np.arange(len(xy)) < half, 0, 2)       # number 1 has no member
            self.xybin = np.array([[1.0, 1.0], [np.nan, np.nan], [2.0, 2.0]])
            self.bin_capacity = np.array([4.0, np.nan, 9.0])
            self.npix = np.array([half, 0, len(xy) - half])

    monkeypatch.setitem(__import__("sys").modules, "powerbin", type("m", (), {"PowerBin": Bins}))
    counts, table = make_bins(tmp_path, "gap", 5.0)
    assert list(counts) == [800, 800]
    assert np.all(np.isfinite(table["SNRBIN"])) and set(table["BIN_ID"]) == {0, 1}


def grid(n=20):
    y, x = (v.ravel().astype(float) for v in np.mgrid[:n, :n])
    return x, y


def connected(mask, x, y):
    n = int(x.max()) + 1
    image = np.zeros((n, n), bool)
    image[y[mask].astype(int), x[mask].astype(int)] = True
    return ndimage.label(image, structure=np.ones((3, 3)))[1] == 1


def test_small_bins_join_an_adjacent_bin_and_stay_connected():
    x, y = grid()
    bins = (x >= 10).astype(int) + 2 * (y >= 10).astype(int)          # four squares of 100
    bins[(x >= 9) & (x <= 10) & (y >= 9) & (y <= 10)] = 4              # a fragment in the middle
    bins[(x == 0) & (y == 0)] = 5                                      # and one in a corner
    out, merged = ExGalPrepare.merge_small_bins(bins, x, y, lambda i: np.sqrt(len(i)), 5.0)
    assert merged == 2 and sorted(np.unique(out)) == [0, 1, 2, 3]
    assert all(connected(out == b, x, y) for b in range(4))
    assert out[(x == 0) & (y == 0)][0] == out[(x == 1) & (y == 0)][0]   # the corner joins its own square


def test_without_a_small_bin_nothing_changes():
    x, y = grid()
    bins = (x >= 10).astype(int) + 2 * (y >= 10).astype(int)
    out, merged = ExGalPrepare.merge_small_bins(bins, x, y, lambda i: np.sqrt(len(i)), 5.0)
    assert merged == 0 and out is bins


def test_a_faint_field_is_not_collapsed_into_one_or_two_bins():
    x, y = grid()
    bins = (x >= 10).astype(int) + 2 * (y >= 10).astype(int)
    out, merged = ExGalPrepare.merge_small_bins(bins, x, y, lambda i: 0.1 * np.sqrt(len(i)), 5.0)
    assert merged < 0 and out is bins                                  # nothing reaches the limit: keep the bins


def test_a_bin_without_a_neighbour_stays():
    x = np.array([0.0, 1.0, 2.0, 3.0, 50.0])
    bins = np.array([0, 0, 1, 1, 2])
    out, merged = ExGalPrepare.merge_small_bins(bins, x, np.zeros(5), lambda i: len(i), 2.0)
    assert merged == 0 and list(out) == [0, 0, 1, 1, 2]


def test_where_too_few_bins_would_remain_a_quarter_of_the_target_is_tried():
    x, y = grid()
    bins = (x >= 10).astype(int)                                     # two large halves, S/N about 14
    for number, row in ((2, 2), (3, 8), (4, 14)):
        bins[(x >= 4) & (x < 7) & (y >= row) & (y < row + 3)] = number    # three blocks of 9: S/N 3
    bins[(x == 15) & (y == 10)] = 5                                   # one element: S/N 1
    snr_of = lambda i: np.sqrt(len(i))
    assert ExGalPrepare.merge_small_bins(bins, x, y, snr_of, 5.0)[1] == -4      # half of 10: two bins would remain
    out, merged, limit = ExGalPrepare.merge_small_bins_to_target(bins, x, y, snr_of, 10.0)
    assert limit == 2.5 and merged == 1 and len(np.unique(out)) == 5
    out, merged, limit = ExGalPrepare.merge_small_bins_to_target(bins, x, y, snr_of, 5.0)
    assert limit == 2.5 and merged == 1                               # the first limit is enough: no second try


@pytest.mark.parametrize("several", [True, False])
def test_an_excluded_spaxel_is_in_no_bin(tmp_path, several):
    """Excluded spaxels carry the negative number of a bin. Bin 0 has no negative number: those next to it take the next bin."""
    x, y = np.arange(12.0), np.zeros(12)
    inside = np.array([3, 4, 8, 9]) if several else np.array([3])
    outside = np.setdiff1d(np.arange(12), inside)
    blank = np.zeros(12)
    bins = ExGalPrepare.define_voronoi_bins(
        0, np.arange(12) + 1, np.array(["t"] * 12), np.array(["c"] * 12), x, y, blank, blank, np.zeros(12, int), blank, blank,
        np.ones(12), np.ones(12), 1.0, np.ones(12), None, 0.0, inside, outside, "x", str(tmp_path) + "/",
        {"CONFIG_FILE": "test", "infiles": []})
    table = fits.getdata(tmp_path / "x_table.fits", 1)
    assert table["BIN_ID"][inside].tolist() == bins.tolist() == list(range(len(inside)))
    assert (table["BIN_ID"][outside] < 0).all()
    assert table["BIN_ID"][[0, 6, 11]].tolist() == ([-1, -1, -3] if several else [-1, -1, -1])


def bin_of_four(level=(1.0, 2.0, 3.0, 10.0), sigma=0.1, n=600, missing=(3,), gap=slice(200, 300), seed=5):
    """Four members of different brightness; in `gap` those of `missing` are masked, with a wrong flux there."""
    rng = np.random.default_rng(seed)
    true = 1.0 + 0.2 * np.sin(np.arange(n) / 40.0)
    spec = true[:, None] * np.array(level) + rng.normal(0, sigma, (n, len(level)))
    error = np.full(spec.shape, sigma)
    for k in missing:
        spec[gap, k], error[gap, k] = 77.0, 1e18
    return true * sum(level), spec, error


def test_a_member_without_data_costs_its_share_and_no_more():
    truth, spec, error = bin_of_four()
    flux, err = ExGalPrepare.coadd_spectra(spec, error)
    gap = np.zeros(len(truth), bool)
    gap[200:300] = True
    assert np.allclose(flux[~gap], spec[~gap].sum(axis=1)) and np.allclose(err[~gap], 0.2)
    factor = 16.0 / 6.0                                     # the member without data has 10 of the 16 parts of the light
    assert np.allclose(err[gap], factor * 0.1 * np.sqrt(3), rtol=0.02)
    pull = (flux - truth)[gap] / err[gap]
    assert abs(pull.mean()) < 0.4 and 0.8 < pull.std() < 1.2


def test_without_a_measurable_level_every_member_counts_the_same():
    _, spec, error = bin_of_four(level=(0.0, 0.0, 0.0, 0.0), missing=(0, 1))
    flux, err = ExGalPrepare.coadd_spectra(spec, error)
    assert np.allclose(err[200:300], 2 * 0.1 * np.sqrt(2))
    assert np.allclose(flux[200:300], 2 * spec[200:300, 2:].sum(axis=1))


def test_a_pixel_without_data_in_every_member_stays_without_data():
    _, spec, error = bin_of_four(missing=(0, 1, 2, 3))
    _, err = ExGalPrepare.coadd_spectra(spec, error)
    assert (err[200:300] > ExGalPrepare.NO_DATA_ERROR).all() and np.allclose(err[300:], 0.2)
    spec[10, 1] = np.nan                                    # no number is no data either
    flux, err = ExGalPrepare.coadd_spectra(spec, error)
    assert np.isfinite(flux).all() and err[10] < 0.4


def test_voronoi_and_spatial_bins_survive_a_masked_spaxel():
    """One spaxel masked over a range: its spatial bin, the Voronoi bin and the bin of the Galactic route keep their errors."""
    truth, spec, error = bin_of_four()
    values, errors, _ = ExGalPrepare.voronoi_binning(np.array([0, 0, 0, 0]), spec, error)
    assert errors.max() < 1 and np.allclose(values[:, 0], truth, atol=5 * errors.max())
    n = 4
    ones, zeros = np.ones(n), np.zeros(n)
    cube = {"x": np.array([0.0, 0.1, 0.2, 0.3]), "y": zeros, "signal": ones, "noise": 0.1 * ones, "snr": 10 * ones,
            "aps_id": np.arange(n) + 1, "z": zeros, "zerr": zeros, "targid": np.array(["t"] * n), "cname": np.array(["c"] * n),
            "healpix": np.zeros(n, int), "spec": spec, "error": error, "wave": 5000.0 + np.arange(len(truth)),
            "x_0": zeros, "y_0": zeros, "pixelsize": 0.5, "velscale": 50.0}
    bins, _ = ExGalPrepare.spatial_bin_with_provenance(cube, 1.0, verbose=False)
    assert bins["n_bins"] == 1
    assert np.allclose(bins["spec"], values) and np.allclose(bins["error"], errors)
