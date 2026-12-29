"""Unit tests for Fortran 2008+ math kernels via cffi ABI."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import sph_harm_y, spherical_jn, spherical_yn

from msspec.math import gaunt, snell_refract, sph_hankel1, wigner_3j, wigner_d, ylm_all


def test_ylm_high_l_matches_scipy() -> None:
    lmax = 60
    theta, phi = 0.73, 1.24
    got = ylm_all(lmax, theta, phi)
    assert np.all(np.isfinite(got))
    # Spot-check high l where single-precision factorial tables used to overflow
    for l_val, m_val in [(0, 0), (1, -1), (1, 1), (30, 29), (32, 32), (60, 0), (60, -59)]:
        idx = l_val * (l_val + 1) + m_val
        ref = sph_harm_y(l_val, m_val, theta, phi)
        assert abs(got[idx] - ref) <= 1e-13


def test_ylm_exact_poles_no_snapping() -> None:
    got_north = ylm_all(5, 0.0, 0.7)
    for l_val in range(6):
        assert abs(got_north[l_val * (l_val + 1)] - np.sqrt((2 * l_val + 1) / (4 * np.pi))) < 1e-14
        for m_val in range(-l_val, l_val + 1):
            if m_val != 0:
                assert got_north[l_val * (l_val + 1) + m_val] == 0.0


def test_sph_hankel1_complex() -> None:
    z = 18.5 + 1.2j
    got = sph_hankel1(20, z)
    ls = np.arange(21)
    ref = spherical_jn(ls, z) + 1j * spherical_yn(ls, z)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)


def test_wigner_d_analytic_l1() -> None:
    beta = 0.65
    d = wigner_d(1, beta)
    c, s = np.cos(beta), np.sin(beta)
    expected = np.array(
        [
            [0.5 * (1 + c), s / np.sqrt(2), 0.5 * (1 - c)],
            [-s / np.sqrt(2), c, s / np.sqrt(2)],
            [0.5 * (1 - c), -s / np.sqrt(2), 0.5 * (1 + c)],
        ]
    )
    np.testing.assert_allclose(d, expected, atol=1e-14)


def test_gaunt_and_3j_basic() -> None:
    assert abs(gaunt(0, 0, 0, 0, 0, 0) - 1.0 / np.sqrt(4.0 * np.pi)) < 1e-14
    assert gaunt(2, 1, 1, 0, 1, 0) == 0.0
    assert abs(wigner_3j(1, 1, 0, 1, -1, 0) - 1.0 / np.sqrt(3.0)) < 1e-14


def test_snell_refract_and_invalid_args() -> None:
    assert snell_refract(0.5, 500.0, 0.0) == pytest.approx(0.5, abs=1e-15)
    with pytest.raises(ValueError):
        ylm_all(-1, 0.0, 0.0)
    with pytest.raises(ValueError):
        snell_refract(0.5, -10.0, 0.0)
