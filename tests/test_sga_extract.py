"""tools/make_sga_extract: the cut and the order of the rows (no download)."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "make_sga_extract", Path(__file__).parents[1] / "tools" / "make_sga_extract.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def test_cut_order_and_missing_shape():
    columns = dict(RA=[20.0, 10.0, 30.0, 40.0], DEC=[0.0, 5.0, -50.0, 1.0], D26=[2.0, 1.0, 9.0, 0.5],
                   BA=[0.5, -1.0, 1.0, 1.0], PA=[45.0, np.nan, 0.0, 0.0])
    assert tool.extract(columns) == ["ra,dec,d26,ba,pa", "10.000000,5.000000,1.000,1.00,0.0",
                                     "20.000000,0.000000,2.000,0.50,45.0"]
