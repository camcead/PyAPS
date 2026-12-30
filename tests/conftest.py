"""Shared pytest configuration.

Several tests exercise real WEAVE data (L1 exposures, calibration files, L2 products).
Point them at your copy with ``PYAPS_TEST_DATA=<PYAPS_DATA>``. When that variable is not
set, any test that fails only because the placeholder data root does not exist is reported
as *skipped* instead of failed, so the suite is green on a machine without WEAVE data while
still failing on real regressions.
"""
import os

import pytest

_PLACEHOLDER = "<PYAPS_DATA>"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if call.when != "call" or call.excinfo is None:
        return
    if os.environ.get("PYAPS_TEST_DATA"):
        return
    # an assertion that quotes the placeholder (from a source file it reads, say) is a real failure
    if _PLACEHOLDER in str(call.excinfo.value) and not call.excinfo.errisinstance(AssertionError):
        report.outcome = "skipped"
        # a report that carries ``wasxfail`` is printed as an expected failure, and pytest crashes on an empty reason
        if hasattr(report, "wasxfail"):
            del report.wasxfail
        report.longrepr = (str(item.fspath), item.location[1] or 0,
                           "Skipped: real WEAVE data not available (set PYAPS_TEST_DATA)")


@pytest.fixture(autouse=True)
def _no_pod_dms_config(monkeypatch):
    """A test never sees the DMS config of the pod it runs on (slurm_profile, slurm_limits ... would change its answers): the lookup of
    PyAPS.aps_dms_settings is switched off; the tests of that module name their own file with PYAPS_DMS_CONFIG or ``--dms-config``."""
    monkeypatch.setenv("PYAPS_DMS_CONFIG", "none")


@pytest.fixture(autouse=True)
def _reset_explorer_state_between_files():
    """Explorer tests (test_aps_explorer.py) can leave EXPLORER.kind set with no
    real data behind it; a later test file that renders the layout would then
    crash in _central_item. Reset the shared default state before every test
    (only if the explorer module is already imported, so no-explorer runs stay light)."""
    import sys

    ex = sys.modules.get("PyAPS.aps_explorer")
    if ex is not None:
        ex.EXPLORER.kind = None
        ex.EXPLORER.file_info = None
    yield
