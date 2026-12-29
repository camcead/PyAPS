"""Point sources from single-exposure fibres with a measured noise (aps_ifu_beam): made-up fibres, no files."""
import numpy as np
from astropy.io import fits
from astropy.table import Table

from PyAPS import aps_ifu_beam as beam

SHAPE, PIX = (90, 90), 0.5


def header():
    h = fits.Header()
    h.update(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=150.0, CRVAL2=30.0, CRPIX1=45.5, CRPIX2=45.5,
             CD1_1=-PIX / 3600, CD2_2=PIX / 3600, CD1_2=0.0, CD2_1=0.0, CUNIT1="deg", CUNIT2="deg", RADESYS="ICRS")
    return h


def made(sources=(), seed=0, gain=(1.0, 1.0, 1.0), offset=(0.0, 0.0, 0.0), bad=(), noise=1.0):
    """fibres of 2.6 arcsec on a hexagonal pattern, three exposures moved by the dither; noise of one unit and point
    sources (x, y, flux); the reported error is half the real one"""
    rng = np.random.default_rng(seed)
    step = 2.7 / PIX
    centres = [(x + (row % 2) * step / 2, row * step * 0.866) for row in range(int(90 / step / 0.866) + 1)
               for x in np.arange(0, 90, step)]
    x, y, k = [], [], []
    for exposure, (dx, dy) in enumerate(((0.0, 0.0), (step / 2, step * 0.29), (0.0, step * 0.58))):
        for cx, cy in centres:
            if 5 <= cx + dx <= 85 and 5 <= cy + dy <= 85:
                x.append(cx + dx)
                y.append(cy + dy)
                k.append(exposure)
    x, y, k = np.array(x), np.array(y), np.array(k)
    value = rng.normal(0.0, noise, x.size)
    distance, share = beam.beam_profile(1.0, 1.3)
    for sx, sy, flux in sources:
        value = value + flux * np.interp(np.hypot(x - sx, y - sy) * PIX, distance, share, right=0.0)
    value = value * np.asarray(gain)[k] + np.asarray(offset)[k]
    for where, light in bad:
        value[where] = light
    sky = [rng.normal(0.0, noise, 60) * gain[k] + offset[k] for k in range(3)]
    return beam.Fibres(value, 0.5 * noise * np.asarray(gain)[k], x, y, k, sky, header(), SHAPE, 1.3)


def test_the_exposures_get_one_scale_the_bad_fibre_goes_and_the_noise_is_measured():
    lights = [(30.0, 30.0, 300.0), (60.0, 55.0, 500.0), (45.0, 65.0, 200.0)]
    fibres = made(lights, gain=(1.0, 1.3, 0.9), bad=((100, -200.0), (400, 200.0)))
    total = len(fibres.value)
    noise, record = beam.clean(fibres)
    assert record["bad_fibres"] == 2 and len(fibres.value) == total - 2       # the two planted, no other
    assert fibres.value.min() > -50 and not np.any((np.abs(fibres.value - 150.0) < 50) & (noise["sigma"] > 0)
                                                    & (np.hypot(fibres.x - 60, fibres.y - 55) * PIX > 8)
                                                    & (np.hypot(fibres.x - 30, fibres.y - 30) * PIX > 8)
                                                    & (np.hypot(fibres.x - 45, fibres.y - 65) * PIX > 8))
    gain = np.array(record["gain"])
    assert np.allclose(gain / gain[0], [1.0, 1.3, 0.9], atol=0.15)      # three stars: about 10 per cent
    assert 1.4 < record["f"] < 2.6 and record["exposures"] == 3          # the error given was half the real one
    assert noise["sigma"].shape == fibres.value.shape


def test_the_threshold_leaves_half_a_peak_per_noise_image():
    rng = np.random.default_rng(5)
    values = rng.normal(3.0, 0.5, 4000)
    t = beam.null_threshold(values, 80)
    assert (values > t).sum() == 40 and beam.null_threshold([], 80) == beam.THRESHOLD_FLOOR


def test_a_point_source_is_found_and_noise_gives_few_false_ones():
    fibres = made([(40.0, 45.0, 60.0)], seed=1)
    noise, record = beam.clean(fibres)
    detector = beam.Detector(fibres, noise, images=40, made_up=120)
    table = beam.source_table(detector, record)
    near = np.hypot(table["x"] - 40.0, table["y"] - 45.0) * PIX <= 2.0
    assert near.sum() == 1 and (~near).sum() <= 2
    assert table.meta["THRESH"] >= beam.THRESHOLD_FLOOR and table.meta["NEXP"] == 3
    assert detector.depth["snr50"] is not None


def test_run_writes_beside_the_patch_tables_and_leaves_them(tmp_path, monkeypatch):
    monkeypatch.setattr(beam, "load_fibres", lambda infiles, **flags: made([(40.0, 45.0, 60.0)], seed=2))
    patches = tmp_path / "x_targets.fits"
    Table(dict(id=[1])).write(patches)
    before = patches.read_bytes()
    (tmp_path / "x_seg2d_summary.json").write_text('{"mode": "sep"}')
    cube, mifu = str(tmp_path / "cube.fits"), str(tmp_path / "mifu.fits")
    for path, mode in ((cube, "LIFU"), (mifu, "mIFU")):
        fits.PrimaryHDU(header=fits.Header([("OBSMODE", mode)])).writeto(path)
    assert beam.run([mifu], tmp_path, "x", beam=True) is None and not (tmp_path / "x_beam_sources.fits").exists()
    record = beam.run([cube], tmp_path, "x", beam=False)
    assert not (tmp_path / "x_beam_sources.fits").exists() and record["exposures"] == 3
    beam.run([cube], tmp_path, "x", beam=True)
    assert (tmp_path / "x_beam_sources.fits").is_file() and patches.read_bytes() == before
    summary = (tmp_path / "x_seg2d_summary.json").read_text()
    assert '"mode": "sep"' in summary and '"fibre_noise"' in summary
