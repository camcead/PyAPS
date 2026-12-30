"""The 'tied' multi-arm solver of aps_rr and the sky-fibre terms of aps_utils (synthetic data; both off by default)."""
import numpy as np
import pytest
import scipy.sparse as sp

aps_rr = pytest.importorskip("PyAPS.aps_rr")
aps_utils = pytest.importorskip("PyAPS.aps_utils")


class Arm:
    def __init__(self, h, n, lo=None, hi=None):
        self.wavehash, self.Rcsr = h, sp.identity(n, format="csr")
        self.wave = np.linspace(lo or (3700.0 if h == "0" else 5900.0), hi or (5900.0 if h == "0" else 9280.0), n)


def basis(n, shift=0.0):
    x = np.linspace(0, 1, n)
    return np.stack([np.ones(n), x, np.sin(26 * x + shift), np.cos(41 * x + shift)], 1)


def solve(f, w, T, **kw):
    arms = [Arm(str(i), len(x)) for i, x in enumerate(f)]
    W, F = np.concatenate(w), np.concatenate(f)
    return aps_rr._patched_calc_zchi2_batch(arms, {a.wavehash: t[None] for a, t in zip(arms, T)}, W, F, W * F, 1,
                                            T[0].shape[1], **kw)


@pytest.fixture
def data(monkeypatch):
    monkeypatch.setattr(aps_rr, "_RR_SOLVER", "tied")
    monkeypatch.setattr(aps_rr, "_SKY_COMPONENTS", {})
    rng = np.random.default_rng(3)
    T, c = [basis(600), basis(800, 0.7)], np.array([5.0, 1.0, 1.0, -0.5])
    f = [t @ c + rng.normal(0, 0.2, len(t)) for t in T]
    return f, [np.full(len(t), 25.0) for t in T], T, c


def test_defaults_off():
    assert aps_rr._RR_SOLVER == "perarm" and not aps_rr._RR_SKY_VAR


def test_equals_the_explicit_penalised_fit(data):
    f, w, T, _ = data
    w[1][380:430] = 0                                      # CCD gap of the second arm
    chi2, coeff = solve(f, w, T)
    F, W = np.concatenate(f), np.concatenate(w)
    terms = aps_rr._LevelTerms([Arm("0", 600), Arm("1", 800)], [600, 800], W, F)
    N = np.zeros((1400, 5))
    for k, sl in enumerate((slice(0, 600), slice(600, 1400))):
        level = 0.15 * abs(np.median(f[k][w[k] > 0]))
        N[sl, 2 * k], N[sl, 2 * k + 1] = level, level * np.linspace(-1, 1, sl.stop - sl.start)
    N[600 + 430:, 4] = aps_rr._RR_CCD_STEP_SIGMA / 0.15 * level
    A = np.hstack([np.vstack(T), N])
    P = np.diag([0.0] * 4 + [1.0] * 5)
    x = np.linalg.solve(A.T @ (W[:, None] * A) + P, A.T @ (W * F))
    assert terms.WN.shape[1] == 5 and np.allclose(coeff[0], x[:4])
    assert np.isclose(chi2[0], np.sum(W * (F - A @ x) ** 2) + x[4:] @ x[4:])


def test_arm_offset_costs_little_and_keeps_the_coefficients(data):
    f, w, T, c = data
    clean = solve(f, w, T)[0][0]
    moved = [f[0], f[1] + 0.5]                             # 10 % of the level
    chi2, coeff = solve(moved, w, T)
    joint = aps_rr._original_calc_zchi2_batch(
        [Arm("0", 600), Arm("1", 800)], {"0": T[0][None], "1": T[1][None]}, np.concatenate(w), np.concatenate(moved),
        np.concatenate(w) * np.concatenate(moved), 1, 4, solve_matrices_algorithm="PCA")[0][0]
    assert chi2[0] - clean < 5 < joint - clean
    assert np.allclose(coeff[0][2:], c[2:], atol=0.05)


def test_flux_units_do_not_matter(data):
    f, w, T, _ = data
    a, b = solve(f, w, T), solve([1e3 * x for x in f], [1e-6 * x for x in w], T)
    assert np.isclose(a[0][0], b[0][0]) and np.allclose(1e3 * a[1], b[1])


def test_archetype_amplitudes_are_not_negative_and_levels_are_returned(data):
    f, w, T, _ = data
    A = [np.hstack([t[:, :2] * [1.0, -1.0], np.zeros((len(t), 4))]) for t in T]
    chi2, coeff = solve(f, w, A, solver_args={"bounds": None}, prior=np.eye(6), solve_matrices_algorithm="BVLS")
    assert coeff.shape == (1, 6) and np.all(coeff[0][:2] >= 0) and np.any(coeff[0][2:] != 0) and np.isfinite(chi2[0])


def test_sky_shape_is_taken_out(data, monkeypatch):
    f, w, T, c = data
    shape = [np.sign(np.sin(np.arange(600) / 9.0)), np.sign(np.cos(np.arange(800) / 7.0))]
    dirty = [x + 2.0 * s for x, s in zip(f, shape)]
    without = solve(dirty, w, T)[0][0]
    monkeypatch.setattr(aps_rr, "_SKY_COMPONENTS", {"0": shape[0][:, None], "1": shape[1][:, None]})
    chi2, coeff = solve(dirty, w, T)
    assert chi2[0] < 0.05 * without and np.allclose(coeff[0][2:], c[2:], atol=0.05)


def test_fine_scan_follows_the_solver(monkeypatch):
    import redrock.fitz as fitz
    monkeypatch.setattr(fitz, "calc_zchi2_batch", fitz.calc_zchi2_batch)
    monkeypatch.setattr(aps_rr, "_RR_SOLVER", "tied")
    aps_rr._bind_fine_scan()
    assert fitz.calc_zchi2_batch is aps_rr._patched_calc_zchi2_batch
    monkeypatch.setattr(aps_rr, "_RR_SOLVER", "perarm")
    aps_rr._bind_fine_scan()
    assert fitz.calc_zchi2_batch is aps_rr._original_calc_zchi2_batch


def test_sky_excess_variance():
    rng = np.random.default_rng(5)
    fl, iv = rng.normal(0, 1, (60, 900)), np.ones((60, 900))
    fl[::4, 300] += 40.0                                   # bright line left in a quarter of the fibres
    fl[7, 600] += 500.0                                    # one cosmic ray
    ex = aps_utils.sky_fibre_excess_variance(fl, iv, np.arange(60))
    assert ex[300] > 200 and ex[600] < 2 and np.median(ex) < 0.3
    assert not aps_utils.sky_fibre_excess_variance(fl, iv, np.arange(5)).any()


def test_sky_components():
    rng = np.random.default_rng(6)
    noise = [(rng.normal(0, 1, (80, 700)), np.ones((80, 700))), (rng.normal(0, 2, (80, 900)), np.full((80, 900), 0.25))]
    assert [c.shape for c in aps_utils.sky_fibre_components(noise)] == [(700, 0), (900, 0)]
    amp = rng.normal(0, 3, 80)
    step = np.where(np.arange(900) > 500, 1.0, 0.2)
    shared = [(noise[0][0] + amp[:, None], noise[0][1]), (noise[1][0] + amp[:, None] * step, noise[1][1])]
    a, b = aps_utils.sky_fibre_components(shared)
    assert a.shape == (700, 1) and b.shape == (900, 1)
    assert abs(np.median(np.abs(a)) - amp.std()) < 0.6
    assert abs(np.median(b[520:, 0]) / np.median(b[:480, 0]) - 5) < 1


def test_conflict_mark():
    from astropy.table import Table
    z, chi = np.linspace(0, 1, 101), np.full(101, 50.0)
    chi[30] = 10.0                                         # coarse scan: z = 0.30
    scan = {i: {"GALAXY:::": dict(redshifts=z, zchi2=chi)} for i in (1, 2, 3)}
    t = Table(dict(APS_ID=[1, 1, 2, 3], ZNUM=[0, 1, 0, 0], Z=[0.3001, 0.7, 0.7, 0.7], ZWARN=[0] * 4, CHI2=[200.0] * 4,
                   DELTACHI2=[5.0, 0.0, 50.0, 150.0], NPIXELS=[110] * 4, NCOEFF=[10] * 4))
    aps_rr._mark_conflicts(t, scan, 60.0)                  # reduced chi2 is 2: gaps of 25 and 75
    assert list(t["ZWARN"]) == [0, 0, aps_rr._ZWARN_APS_WEAK, 0]
    aps_rr._mark_conflicts(t, scan, float("inf"))
    assert list(t["ZWARN"]) == [0, 0, aps_rr._ZWARN_APS_WEAK, aps_rr._ZWARN_APS_WEAK]
    # a bright target: the gap is huge, but the fallback check found another class (16) or redshift (18); ratio (17) is no reason
    t["DELTACHI2"], t["ZWARN"], t["ZNUM"] = [1e5] * 4, [1 << 16, 0, 1 << 17, 1 << 18], [0, 1, 0, 0]
    aps_rr._mark_conflicts(t, scan, 60.0)
    assert [bool(x & 4) for x in t["ZWARN"]] == [True, False, False, True]


def mode_file(path, mode):
    from astropy.io import fits
    hdu = fits.PrimaryHDU()
    hdu.header["OBSMODE"] = mode
    hdu.writeto(path)
    return path


def test_profile_by_mode(tmp_path, monkeypatch):
    for name in aps_rr._SWITCHES:
        monkeypatch.setattr(aps_rr, name, getattr(aps_rr, name))
        monkeypatch.delenv("APS" + name, raising=False)
    mos, lifu = mode_file(tmp_path / "MOS.fits", "MOS"), mode_file(tmp_path / "LIFU.fits", "LIFU")
    aps_rr._use_profile("measured", [mos], {"_RR_SWAP_RULE"})
    assert aps_rr._RR_SOLVER == "tied" and not aps_rr._RR_ARM_BALANCE and aps_rr._RR_SWAP_RULE == "off" and aps_rr._RR_DUST == "all" and aps_rr._RR_RANGE_PRIOR
    monkeypatch.setattr(aps_rr, "_RR_SOLVER", "perarm")
    monkeypatch.setattr(aps_rr, "_RR_DUST", "off")
    aps_rr._use_profile("measured", [lifu], set())
    assert aps_rr._RR_SOLVER == "perarm" and aps_rr._RR_DUST == "off" and aps_rr._RR_SWAP_RULE == "none"
    with pytest.raises(ValueError):
        aps_rr._use_profile("nonsense", [], set())


@pytest.mark.parametrize("failures, solver, card", [(0, "tied", "measured"), (1, "tied", "measured"), (2, "perarm", "none")])
def test_header_names_the_profile_that_was_used(failures, solver, card, tmp_path, monkeypatch):
    """The header read fails `failures` times, the reader then works: settings and RRPROF must agree."""
    for name in aps_rr._SWITCHES:
        monkeypatch.delenv("APS" + name, raising=False)
    monkeypatch.setattr(aps_rr, "_RR_SOLVER", "perarm")
    monkeypatch.setattr(aps_rr, "_RR_PROFILE", "measured")
    real, left, seen = aps_rr.fits.getheader, [failures], {}

    def getheader(*args, **kwargs):
        if left[0]:
            left[0] -= 1
            raise OSError("network fault")
        return real(*args, **kwargs)

    def reader(*args, **kwargs):
        seen.update(solver=aps_rr._RR_SOLVER, card=aps_rr._switch_cards()["RRPROF"][0])
        raise RuntimeError("stop here")

    monkeypatch.setattr(aps_rr.fits, "getheader", getheader)
    monkeypatch.setattr(aps_rr.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(aps_rr, "read_spectra", reader)
    with pytest.raises(RuntimeError):
        aps_rr.rrweave_worker([str(mode_file(tmp_path / "MOS.fits", "MOS"))], None, raise_errors=True)
    assert seen == dict(solver=solver, card=card)
    assert aps_rr._RR_PROFILE == "measured"                                    # the next call has its own chance


@pytest.mark.parametrize("name", ["", "none", "off"])
def test_a_profile_without_a_name_is_an_error(name):
    with pytest.raises(ValueError, match="rr_profile must be one of"):
        aps_rr.rrweave_worker([], None, rr_profile=name)


def test_options_do_not_act_on_the_next_call(tmp_path, monkeypatch):
    """rrweave_worker puts every switch back, also when it fails, and gives Redrock its own functions back."""
    import redrock.fitz as fitz
    import redrock.zfind as zfind
    import redrock.zscan as zscan
    for name in aps_rr._SWITCHES:
        monkeypatch.delenv("APS" + name, raising=False)
    before = [getattr(aps_rr, n) for n in aps_rr._SWITCHES]
    seen = {}

    def stop(*args, **kwargs):
        seen.update({n: getattr(aps_rr, n) for n in aps_rr._SWITCHES}, fitz=zfind.fitz, scan=zscan.calc_zchi2)
        raise RuntimeError("stop here")

    monkeypatch.setattr(aps_rr, "read_spectra", stop)
    mos = mode_file(tmp_path / "MOS.fits", "MOS")
    for options in (dict(rr_profile="measured"), dict(rr_solver="joint", rr_gap_cut=9.0, rr_class_hint="warn", rr_dust="all")):
        with pytest.raises(RuntimeError):
            aps_rr.rrweave_worker([str(mos)], None, raise_errors=True, **options)
        assert [getattr(aps_rr, n) for n in aps_rr._SWITCHES] == before
        assert zfind.fitz is aps_rr._original_fitz and zscan.calc_zchi2 is aps_rr._original_calc_zchi2
        assert fitz.calc_zchi2_batch is aps_rr._original_calc_zchi2_batch
        if options.get("rr_profile"):
            assert seen["_RR_SOLVER"] == "tied" and seen["_RR_DUST"] == "all" and seen["fitz"] is not aps_rr._original_fitz
    assert seen["_RR_SOLVER"] == "joint" and seen["_RR_GAP_CUT"] == 9.0 and seen["fitz"] is aps_rr._original_fitz


@pytest.mark.parametrize("env,option,mode,tied,swap", [
    (None, None, "MOS", True, "none"), (None, None, "LIFU", False, "none"), (None, None, "mIFU", False, "none"), ("", None, "MOS", True, "none"),
    (None, "legacy", "MOS", False, "off"), ("legacy", None, "MOS", False, "off"), ("legacy", None, "LIFU", False, "off"),
    ("legacy", "measured", "MOS", True, "none")])
def test_measured_is_the_default_and_legacy_the_way_back(env, option, mode, tied, swap, tmp_path):
    """In a fresh process, as the default is read at import."""
    import os
    import subprocess
    import sys
    f = mode_file(tmp_path / "x.fits", mode)
    code = ("from PyAPS import aps_rr\n"
            "def stop(*a, **k): raise RuntimeError('READ %%s %%s %%s %%s %%s' %% (aps_rr._RR_SOLVER, aps_rr._RR_SWAP_RULE, aps_rr._RR_DUST, aps_rr._RR_ARM_BALANCE, aps_rr._RR_RANGE_PRIOR))\n"
            "aps_rr.read_spectra = stop\n"
            "aps_rr.rrweave_worker([%r], None, raise_errors=True, rr_profile=%r)" % (str(f), option))
    keep = {k: v for k, v in os.environ.items() if not k.startswith("APS_RR_")}
    keep["PYTHONPATH"] = os.pathsep.join(sys.path)
    if env is not None:
        keep["APS_RR_PROFILE"] = env
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=keep, timeout=300)
    assert "READ %s %s %s %s %s" % (("tied", swap, "all", False, True) if tied else ("perarm", swap, "off", True, False)) in out.stderr, out.stderr[-500:]


@pytest.mark.parametrize("value,option", [(None, ""), ("None", ""), ("", ""), ("measured", " --rr_profile measured"),
                                          ("legacy", " --rr_profile legacy"), ("False", " --rr_profile legacy"), ("off", " --rr_profile legacy")])
def test_profile_key_of_the_script_parameters(value, option):
    from PyAPS.aps_runner import rr_profile_option
    assert rr_profile_option({} if value is None else {"rr_profile": value}) == option


def test_headers_say_how_the_product_was_made(tmp_path, monkeypatch):
    from astropy.io import fits
    from astropy.table import Table
    monkeypatch.setattr(aps_rr, "_RR_SOLVER", "tied")
    monkeypatch.setattr(aps_rr, "_RR_CONFLICT_CUT", float("inf"))
    monkeypatch.setattr(aps_rr, "_SKY_COMPONENTS", {"0": np.zeros((5, 3))})
    aps_rr.rr_write_fits(str(tmp_path / "z.fits"), Table(dict(Z=[0.1])), [])
    for ext in (0, 1):
        h = fits.getheader(tmp_path / "z.fits", ext)
        assert h["RRSOLVER"] == "tied" and h["RRPROF"] == "measured" and h["RRSKYN"] == 3 and h["RRCONFL"] == "inf" and h["RRDUST"] == "off" and not h["RRRANGE"]


def test_ccd_split_ignores_telluric_bands():
    wave = np.linspace(5900.0, 9280.0, 3000)
    w = np.ones(3000)
    w[(wave > 8130) & (wave < 8350)] = 0
    assert aps_rr._ccd_split(wave, w) is None              # a long masked run, but not a CCD gap
    w[(wave > 7540) & (wave < 7680)] = 0
    assert abs(wave[aps_rr._ccd_split(wave, w)] - 7680) < 3
    blue = np.linspace(3700.0, 5900.0, 3000)
    assert abs(blue[aps_rr._ccd_split(blue, ((blue < 5450) | (blue > 5565)).astype(float))] - 5565) < 3


def test_one_arm_alone_uses_the_tied_solver(data):
    f, w, T, c = data
    w[1][380:430] = 0
    step, W, arm = f[1] + 0.5 * (np.arange(800) >= 430), w[1], [Arm("r", 800, 5900.0, 9280.0)]
    args = (arm, {"r": T[1][None]}, W, step, W * step, 1, 4)
    chi2, coeff = aps_rr._patched_calc_zchi2_batch(*args)
    plain = aps_rr._original_calc_zchi2_batch(*args, solve_matrices_algorithm="PCA")[0][0]
    assert chi2[0] < 0.9 * plain and np.allclose(coeff[0][2:], c[2:], atol=0.06)


class TestDust:
    """rr_dust: STAR templates reddened by a fitted E(B-V) between 0 and the map value of the line of sight."""

    @staticmethod
    def spectrum(ebv, noise=0.02, seed=1):
        """A star-like and a galaxy-like template on two arms; the data are the first one behind dust."""
        rng = np.random.default_rng(seed)
        arms = [Arm("0", 2000, 3700, 5900), Arm("1", 3000, 5900, 9280)]
        star = [(1.0 + 0.5 * np.sin(a.wave / 37.0))[:, None] for a in arms]
        dust = [10 ** (-0.4 * ebv * aps_rr._dust_curve(a)) for a in arms]
        flux = [10 * t[:, 0] * d + rng.normal(0, noise, len(a.wave)) for t, d, a in zip(star, dust, arms)]
        return arms, star, flux, [np.full(len(a.wave), noise ** -2) for a in arms]

    @pytest.fixture(autouse=True)
    def clean(self, monkeypatch):
        pytest.importorskip("desiutil.dust")
        monkeypatch.setattr(aps_rr, "_RR_SOLVER", "tied")
        monkeypatch.setattr(aps_rr, "_SKY_COMPONENTS", {})
        monkeypatch.setattr(aps_rr, "_DUST_CURVES", {})

    def fit(self, arms, T, flux, weights, **kw):
        w, f = np.concatenate(weights), np.concatenate(flux)
        return aps_rr._patched_calc_zchi2_batch(arms, {a.wavehash: t[None] for a, t in zip(arms, T)}, w, f, w * f, 1, T[0].shape[1], **kw)

    @pytest.mark.parametrize("ebv", [0.0, 0.31, 1.5, 3.0])
    def test_finds_the_reddening(self, ebv):
        arms, T, flux, weights = self.spectrum(ebv)
        terms = aps_rr._LevelTerms(arms, [len(f) for f in flux], np.concatenate(weights), np.concatenate(flux))
        for positive in (True, False):
            assert abs(terms.best_ebv(T, 3.5, "STAR", positive) - ebv) < 0.1

    @pytest.mark.parametrize("mode,cls,limit,good", [("star", "STAR", 2.0, True), ("star", "STAR", 0.5, False), ("star", "GALAXY", 2.0, False),
                                                     ("all", "GALAXY", 1.5, True), ("all", "QSO", 0.5, False), ("off", "STAR", 2.0, False)])
    def test_who_is_reddened_and_by_how_much(self, mode, cls, limit, good, monkeypatch):
        arms, T, flux, weights = self.spectrum(1.5)
        for a in arms:
            a.aps_ebv = limit                              # SFD value of the line of sight
        monkeypatch.setattr(aps_rr, "_RR_DUST", mode)
        monkeypatch.setattr(aps_rr, "_FIT_CLASS", cls)
        chi2, coeff = self.fit(arms, T, flux, weights)
        assert (chi2[0] < 2 * 5000) == good
        if good:
            assert abs(coeff[0][0] / 10 - 1) < 0.1         # the unreddened amplitude

    def test_no_effect_without_dust_on_the_line_of_sight(self, monkeypatch):
        arms, T, flux, weights = self.spectrum(0.0)
        monkeypatch.setattr(aps_rr, "_FIT_CLASS", "STAR")
        off = self.fit(arms, T, flux, weights)
        monkeypatch.setattr(aps_rr, "_RR_DUST", "star")
        for a in arms:
            a.aps_ebv = 0.04
        on = self.fit(arms, T, flux, weights)
        assert off[0][0] == on[0][0] and np.array_equal(off[1], on[1])

    @pytest.mark.parametrize("cls", ["STAR", "GALAXY", "QSO"])
    @pytest.mark.parametrize("real", [0.0, 0.7, 1.5, 1.8])
    def test_a_wrong_map_does_not_decide(self, cls, real, monkeypatch):
        """The map says 1.5. Whatever the real dust is, the right template fits, at a bounded cost."""
        arms, T, flux, weights = self.spectrum(real)
        monkeypatch.setattr(aps_rr, "_RR_DUST", "all")
        monkeypatch.setattr(aps_rr, "_FIT_CLASS", cls)
        free = self.fit(arms, T, flux, weights)[0][0] if real == 0 else None
        for a in arms:
            a.aps_ebv = 1.5
        chi2, coeff = self.fit(arms, T, flux, weights)
        most = -2 * np.log(aps_rr._DUST_OUTLIER)
        assert chi2[0] < 1.1 * 5000 and abs(coeff[0][0] / 10 - 1) < 0.1
        if real == 0:
            assert -2 < chi2[0] - free < most + 0.1

    def test_no_fitted_amount_for_galaxies_behind_opaque_dust(self):
        arms, T, flux, weights = self.spectrum(0.7)
        terms = aps_rr._LevelTerms(arms, [len(f) for f in flux], np.concatenate(weights), np.concatenate(flux))
        assert terms.best_ebv(T, 2.5, "QSO", True) == 2.5 and abs(terms.best_ebv(T, 2.5, "STAR", True) - 0.7) < 0.1

    def test_prior(self):
        p = aps_rr._dust_penalty
        assert p(1.0, 1.0, "GALAXY") == 0 and p(0.0, 1.0, "STAR") == 0 and p(1.0, 1.0, "STAR") == 0
        assert 0 < p(0.9, 1.0, "QSO") < p(0.5, 1.0, "QSO") <= -2 * np.log(aps_rr._DUST_OUTLIER) + 1e-9
        assert p(1.4, 1.0, "STAR") == p(1.4, 1.0, "GALAXY") > 0
        from redrock.constants import min_deltachi2
        assert p(0.0, 9.0, "GALAXY") < min_deltachi2          # what only the map decides is always marked by Redrock

    def test_curve_belongs_to_the_wavelengths(self):
        """Two files can use the same arm name for grids of the same length."""
        a, b = Arm("0", 2000, 3700, 5900), Arm("0", 2000, 4700, 5500)
        first, second = aps_rr._dust_curve(a), aps_rr._dust_curve(b)
        assert abs(first[0] - second[0]) > 0.3 and np.array_equal(aps_rr._dust_curve(a), first)

    def test_galaxy_behind_opaque_dust_is_marked(self, monkeypatch):
        from astropy.table import Table
        t = Table(dict(APS_ID=[1, 1, 2, 3, 4], ZNUM=[0, 1, 0, 0, 0], CLASS=["QSO", "GALAXY", "GALAXY", "STAR", "GALAXY"], ZWARN=[0] * 5))
        monkeypatch.setattr(aps_rr, "_DUST_MAP", {1: 4.6, 2: 1.9, 3: 6.0})
        assert aps_rr._mark_behind_dust(t) == 1 and list(t["ZWARN"]) == [aps_rr._ZWARN_APS_WEAK, 0, 0, 0, 0]

    def test_missing_map_is_not_an_error(self, monkeypatch):
        class Target:
            meta, spectra = {"TARGRA": [10.0], "TARGDEC": [20.0]}, [Arm("0", 10)]

        def missing(*a, **k):
            raise FileNotFoundError("no map")
        monkeypatch.setattr(aps_rr, "get_sfd_ebv", missing)
        assert aps_rr._set_line_of_sight_dust([Target()])[0] == 0 and not hasattr(Target.spectra[0], "aps_ebv")


@pytest.mark.parametrize("gap,changed", [(11.5, True), (13.5, False), (-5.0, False)])
def test_range_prior(gap, changed):
    """A STAR that is behind a QSO by less than 2 ln(ratio of the ranges searched) = 12.4 wins, and is marked."""
    from astropy.table import Table
    z = {"QSO:::LOZ": np.linspace(0.05, 1.6, 9), "QSO:::HIZ": np.linspace(1.4, 6.993, 9), "STAR:::K": np.linspace(-0.002, 0.00205, 9)}
    chi2 = np.array([1000.0, 1000.0 + gap] if gap > 0 else [1000.0 + gap, 1000.0])
    order = ["QSO", "STAR"] if gap > 0 else ["STAR", "QSO"]
    t = Table(dict(APS_ID=[7, 7], ZNUM=[0, 1], Z=[2.0, 0.0] if gap > 0 else [0.0, 2.0], ZERR=[1e-4, 1e-4], ZWARN=[0, 0], CLASS=order,
                   CHI2=chi2, DELTACHI2=[abs(gap), 0.0], NPIXELS=[900, 900], NCOEFF=[4, 5]))
    assert aps_rr._apply_range_prior(t, {7: {k: dict(redshifts=v) for k, v in z.items()}}) == int(changed)
    assert t["CLASS"][0] == ("STAR" if changed or gap < 0 else "QSO")
    assert bool(t["ZWARN"][0] & aps_rr._ZWARN_APS_WEAK) == changed
    if changed:
        assert t["Z"][0] == 0 and t["DELTACHI2"][0] == -gap
