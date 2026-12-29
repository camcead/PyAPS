"""The 'tied' multi-arm solver of aps_rr and the sky-fibre terms of aps_utils (synthetic data; both off by default)."""
import numpy as np
import pytest
import scipy.sparse as sp

aps_rr = pytest.importorskip("PyAPS.aps_rr")
aps_utils = pytest.importorskip("PyAPS.aps_utils")


class Arm:
    def __init__(self, h, n):
        self.wavehash, self.Rcsr = h, sp.identity(n, format="csr")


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
    w[1][380:420] = 0                                      # CCD gap of the second arm
    chi2, coeff = solve(f, w, T)
    F, W = np.concatenate(f), np.concatenate(w)
    terms = aps_rr._LevelTerms([Arm("0", 600), Arm("1", 800)], [600, 800], W, F)
    N = np.zeros((1400, 5))
    for k, sl in enumerate((slice(0, 600), slice(600, 1400))):
        level = 0.15 * abs(np.median(f[k][w[k] > 0]))
        N[sl, 2 * k], N[sl, 2 * k + 1] = level, level * np.linspace(-1, 1, sl.stop - sl.start)
    N[600 + 420:, 4] = aps_rr._RR_CCD_STEP_SIGMA / 0.15 * level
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
    assert list(t["ZWARN"]) == [0, 0, 4096, 0]
    aps_rr._mark_conflicts(t, scan, float("inf"))
    assert list(t["ZWARN"]) == [0, 0, 4096, 4096]


def test_profile_by_mode_and_no_leak(tmp_path, monkeypatch):
    from astropy.io import fits
    names = ("_RR_SOLVER", "_RR_ARM_BALANCE", "_RR_SKY_VAR", "_RR_SWAP_RULE", "_RR_CONFLICT_CUT", "_RR_BEFORE_PROFILE")
    for name in names:
        monkeypatch.setattr(aps_rr, name, getattr(aps_rr, name))
        monkeypatch.delenv("APS" + name, raising=False)
    before = [getattr(aps_rr, n) for n in names]
    for mode in ("MOS", "LIFU"):
        hdu = fits.PrimaryHDU()
        hdu.header["OBSMODE"] = mode
        hdu.writeto(tmp_path / (mode + ".fits"))
    aps_rr._use_profile("measured", [tmp_path / "MOS.fits"], {"_RR_SWAP_RULE"})
    assert aps_rr._RR_SOLVER == "tied" and not aps_rr._RR_ARM_BALANCE and aps_rr._RR_SWAP_RULE == "off"
    aps_rr._use_profile("measured", [tmp_path / "LIFU.fits"], set())
    assert aps_rr._RR_SOLVER == "perarm" and aps_rr._RR_ARM_BALANCE and aps_rr._RR_SWAP_RULE == "none"
    aps_rr._use_profile("", [], set())
    assert [getattr(aps_rr, n) for n in names] == before
    with pytest.raises(ValueError):
        aps_rr._use_profile("nonsense", [], set())
