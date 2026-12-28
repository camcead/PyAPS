"""Scale of the model stored by gen_zspec (MODEL_RR_<arm>). Synthetic, no WEAVE data.

Redrock evaluates a template or archetype without a (1+z) flux factor, so a
stored model equals the evaluated one only with the fix on. The default keeps
the historical (1+z) product.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
from PyAPS import aps_rr  # noqa: E402

Z = 0.5
WAVE = np.linspace(4000.0, 5000.0, 50)
LEVEL = 10.0
# curved, so that the constant and slope fitted per arm cannot absorb a wrong scale
SHAPE = 1.0 + ((WAVE - 4500.0) / 500.0) ** 2


class Template:
    full_type = "GALAXY"
    _version = "0"
    nbasis = 1

    def eval(self, coeff, wave, z):
        return coeff[0] * SHAPE


class Archetype:
    _version = "0"

    def eval(self, subtype, coeff, wave, z, R=None):
        return coeff[0] * SHAPE


class DistTemplate:
    template = _template = Template()


class Spectrum:
    wave = WAVE
    flux = LEVEL * SHAPE
    ivar = np.ones(len(WAVE))
    R = sp.identity(len(WAVE), format="csr")


class Target:
    id = 1
    spectra = [Spectrum()]

    def sharedmem_unpack(self):
        pass


def model(archetype):
    zbest = Table({"APS_ID": [1], "TARGID": ["t"], "CNAME": ["c"], "Z": [[Z, Z]],
                   "CLASS": [["GALAXY", "GALAXY"]],
                   "SUBCLASS": [["a", "a"] if archetype else ["", ""]],
                   "COEFF": [[[LEVEL], [LEVEL]]]},
                  masked=True)  # as the pipeline builds it
    meta = dict(setups=["B"], files=["x.fit"], funits=1e-18, stitched=False)
    out = aps_rr.gen_zspec(zbest, [Target()], meta, [DistTemplate()],
                           darchetypes={"GALAXY": Archetype()} if archetype else None)
    return np.asarray(out["MODEL_RR_B"][0])[0]  # rank 0 of the first target


@pytest.mark.parametrize("archetype", [False, True])
def test_model_scale(archetype, monkeypatch):
    monkeypatch.setattr(aps_rr, "_RR_MODEL_FIX", True)
    np.testing.assert_allclose(model(archetype), LEVEL * SHAPE)
    monkeypatch.setattr(aps_rr, "_RR_MODEL_FIX", False)
    got = model(archetype)
    if archetype:
        # the per-arm constant and slope hide part of the factor, not all of it
        assert np.max(np.abs(got - LEVEL * SHAPE)) > 0.5
    else:
        np.testing.assert_allclose(got, LEVEL * SHAPE * (1 + Z))
