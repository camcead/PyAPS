"""--rr_swap_warning: an answer swapped by the APS fallback also carries the doubtful bit 12. Synthetic."""
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
from PyAPS import aps_rr  # noqa: E402

DOUBTFUL = 0xFFFF | (1 << 20)


def run(monkeypatch, warning):
    """Archetype says STAR at z=0.001; the coarse scan says GALAXY at z=0.58, which is rank 1."""
    monkeypatch.setattr(aps_rr, "_RR_SWAP_WARNING", warning)
    monkeypatch.setattr(aps_rr, "_pca_reliability_check", lambda *a: dict(z_pca=0.58, reliable=True, dv_coarse=0.0))
    zfitall = Table(dict(APS_ID=[1, 1], ZNUM=[0, 1], CHI2=[900.0, 1500.0], Z=[0.001, 0.58], ZERR=[1e-4, 1e-4],
                         ZWARN=[0, 0], CLASS=["STAR", "GALAXY"], DELTACHI2=[50.0, 0.0]))
    scandata = {1: {"GALAXY:::": dict(redshifts=np.array([0.1, 0.58]), zchi2=np.array([2000.0, 1000.0]))}}
    out, _ = aps_rr._apply_archetype_fallback(zfitall, scandata, {})
    return out[out["ZNUM"] == 0][0]


def test_off_leaves_the_swapped_answer_unmarked(monkeypatch):
    best = run(monkeypatch, False)
    assert best["ZWARN"] >> 19 & 1 and not best["ZWARN"] & DOUBTFUL


def test_on_marks_it_and_changes_nothing_else(monkeypatch):
    off, on = run(monkeypatch, False), run(monkeypatch, True)
    assert on["ZWARN"] == off["ZWARN"] | 4096
    assert (on["Z"], on["CLASS"]) == (off["Z"], off["CLASS"])
