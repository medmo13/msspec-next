"""Final pre-v0.1.0 ABI v17 & schema v1 freeze audit (v0.0.42)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import msspec
from evals.e6_engineering import run_e6
from msspec._capi import EXPECTED_ABI_VERSION, get_capi
from msspec._io import SCHEMA_VERSION

_ROOT = Path(__file__).resolve().parent.parent


def test_abi_v17_and_schema_v1_frozen() -> None:
    """Lock ABI v17, exact 7 C/Fortran struct byte sizes, and JSON/HDF5 schema_version=1."""
    assert EXPECTED_ABI_VERSION == 17
    capi = get_capi()
    assert int(capi.lib.msspec_abi_version()) == 17

    sizes = np.zeros(7, dtype=np.int32)
    ierr = int(capi.lib.msspec_capi_struct_sizes(capi.ffi.cast("int32_t *", sizes.ctypes.data)))
    assert ierr == 0
    assert list(map(int, sizes)) == [72, 56, 96, 192, 168, 120, 32]
    assert SCHEMA_VERSION == 1


def test_zero_f77_and_version_strictly_under_0_1_0() -> None:
    """Verify zero F77 artifacts (E6), version == 0.0.42 (< 0.1.0), and E0-E9 registered."""
    parts = [int(x) for x in msspec.__version__.split(".")]
    assert (parts[0], parts[1]) == (0, 0), f"Expected 0.0.x, got {msspec.__version__}"
    assert parts[2] >= 42, f"Expected >= 0.0.42, got {msspec.__version__}"

    e6 = run_e6()
    assert e6["passed"], f"E6 engineering gate failed: {e6}"

    runner_src = (_ROOT / "evals" / "runner.py").read_text(encoding="utf-8")
    for tier in range(10):
        assert f"run_e{tier}" in runner_src, f"Missing run_e{tier} in evals/runner.py"
