"""--arms_ratio gives one number per cube; what reads the single exposures behind the cubes must hand APSOB the number
of each file's own arm. Synthetic files, no network."""
import numpy as np
import pytest
from astropy.io import fits

from PyAPS import aps_ifu_beam, aps_ifu_collapse, aps_ifu_expscale, aps_ifu_noise, aps_ifu_segment, aps_ifu_sources

RATIO = {"WEAVEBLUE": 0.9, "WEAVERED": 1.1}


class Read(Exception):
    pass


@pytest.fixture
def field(tmp_path, monkeypatch):
    """two arm cubes (red first) and two exposures of each; load_arms checks its list as aps_utils.l1_fileinfo does"""
    def write(name, camera, crval):
        primary = fits.PrimaryHDU()
        primary.header["CAMERA"], primary.header["OBSMODE"] = camera, "LIFU"
        image = fits.ImageHDU(np.zeros((2, 40, 40), "f4"))
        for key, value in dict(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CTYPE3="AWAV", CRVAL1=150.0, CRVAL2=20.0,
                               CRVAL3=crval, CRPIX1=20.0, CRPIX2=20.0, CRPIX3=1.0, CDELT1=-0.5 / 3600,
                               CDELT2=0.5 / 3600, CDELT3=1.0, CUNIT1="deg", CUNIT2="deg", RADESYS="ICRS").items():
            image.header[key] = value
        fits.HDUList([primary, image]).writeto(tmp_path / name)
        return str(tmp_path / name)

    cubes = [write("red.fit", "WEAVERED", 6000.0), write("blue.fit", "WEAVEBLUE", 4000.0)]
    singles = {arm: [write(f"{arm}{k}.fit", arm, 0.0) for k in (1, 2)] for arm in RATIO}
    both = list(zip(singles["WEAVEBLUE"], singles["WEAVERED"]))          # blue first: not the order of the cubes

    def groups(files):
        arms = [str(fits.getheader(f)["CAMERA"]) for f in files]
        return [list(pair) for pair in both] if len(arms) == 2 else [[f] for f in singles[arms[0]]]

    seen = []

    def load_arms(files, arms_ratio=None, **_flags):
        assert len(arms_ratio) == len(files), "number of elements in arms_ratio param and infiles are not consistent"
        for path, value in zip(files, arms_ratio):
            assert value == RATIO[fits.getheader(path)["CAMERA"]]
        seen.append(list(files))
        raise Read

    monkeypatch.setattr(aps_ifu_noise, "exposure_groups", groups)
    monkeypatch.setattr(aps_ifu_collapse, "load_arms", load_arms)
    monkeypatch.setattr(aps_ifu_collapse, "cube_grid", lambda files: ((40, 40), fits.getheader(files[0], 1)))
    for module in (aps_ifu_sources, aps_ifu_beam, aps_ifu_segment, aps_ifu_noise):
        if hasattr(module, "aps_ifu_positions"):
            monkeypatch.setattr(module.aps_ifu_positions, "placement_column", lambda *a, **k: "TARG")
    return cubes, seen


def exposure_scale(cubes, flags):
    aps_ifu_expscale.exposure_scale(cubes, **flags)


def load_field(cubes, flags):
    aps_ifu_sources.load_field(cubes, **flags)


def load_field_fibres(cubes, flags):
    aps_ifu_beam.load_fibres(cubes, **flags)


def noise_images(cubes, flags):
    aps_ifu_segment.noise_images(cubes, np.zeros((40, 40)), fits.getheader(cubes[0], 1), None, 0.5, **flags)


def field_noise_images(cubes, flags):
    aps_ifu_noise.field_noise_images(cubes, np.zeros((40, 40)), fits.getheader(cubes[0], 1), **flags)


def slit_correction(cubes, flags):
    aps_ifu_segment.slit_correction(cubes, fits.getheader(cubes[0], 1), (40, 40), **flags)


@pytest.mark.parametrize("reader", [exposure_scale, load_field, load_field_fibres, noise_images, field_noise_images,
                                    slit_correction])
def test_each_single_exposure_gets_the_ratio_of_its_arm(field, monkeypatch, reader):
    cubes, seen = field
    if reader is load_field:                     # it asks for the exposure scales first
        monkeypatch.setattr(aps_ifu_expscale, "exposure_scale",
                            lambda files, **f: dict(gain=[], applied=[], weights="old"))
    flags = dict(sens_corr=True, arms_ratio=[RATIO["WEAVERED"], RATIO["WEAVEBLUE"]])
    try:
        reader(cubes, flags)
    except Read:
        pass
    assert seen                                  # it got past the check of the list


def test_flags_for_refuses_what_it_cannot_tell(field):
    cubes, _seen = field
    assert aps_ifu_collapse.flags_for(["x"], cubes, dict(sens_corr=False)) == dict(sens_corr=False)
    with pytest.raises(ValueError, match="2 files"):
        aps_ifu_collapse.flags_for(cubes, cubes, dict(arms_ratio=[1.0]))
    with pytest.raises(ValueError, match="no arms_ratio"):
        aps_ifu_collapse.flags_for(["x"], cubes, dict(arms_ratio=[1.0, 1.0]))
