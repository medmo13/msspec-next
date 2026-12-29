"""Unit tests for vectorized R-factors and curve metrics."""

from __future__ import annotations

import numpy as np
import pytest

from msspec.rfactor import l2_rel_err, max_rel_err, pearson_r, r1, r2, r_pendry, r_zanazzi_jona


def test_rfactors_identical_and_scaled() -> None:
    x = np.linspace(-70.0, 70.0, 141)
    y = 1.0 + 0.3 * np.cos(np.deg2rad(3.0 * x)) + 0.1 * np.sin(np.deg2rad(7.0 * x))
    assert l2_rel_err(y, y) == 0.0
    assert max_rel_err(y, y) == 0.0
    assert pearson_r(y, y) == pytest.approx(1.0, abs=1e-14)
    assert r1(y, 2.5 * y) == pytest.approx(0.0, abs=1e-14)
    assert r2(y, 2.5 * y) == pytest.approx(0.0, abs=1e-14)
    assert r_pendry(x, y, y) == pytest.approx(0.0, abs=1e-14)
    assert r_zanazzi_jona(x, y, y) == pytest.approx(0.0, abs=1e-14)


def test_rfactors_shifted_curve_nonzero() -> None:
    x = np.linspace(-70.0, 70.0, 141)
    y1 = 1.0 + 0.3 * np.cos(np.deg2rad(4.0 * x))
    y2 = 1.0 + 0.3 * np.cos(np.deg2rad(4.0 * (x - 5.0)))
    assert r_pendry(x, y1, y2) > 0.05
    assert r2(y1, y2) > 0.005
