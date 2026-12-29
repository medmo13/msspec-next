"""E1: High-precision math kernel evaluations against SciPy and exact identities."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import sph_harm_y, spherical_jn, spherical_yn

from msspec.math import gaunt, snell_refract, sph_hankel1, wigner_3j, wigner_d, ylm_all


def _scipy_ylm_packed(lmax: int, theta: float, phi: float) -> NDArray[np.complex128]:
    out = np.empty((lmax + 1) ** 2, dtype=np.complex128)
    for l_val in range(lmax + 1):
        for m_val in range(-l_val, l_val + 1):
            out[l_val * (l_val + 1) + m_val] = sph_harm_y(l_val, m_val, theta, phi)
    return out


def eval_ylm() -> dict[str, object]:
    """Verify Y_l^m up to lmax=60 (anti-B5/B6 overflow + no pole snapping)."""
    lmax = 60
    thetas = [0.0, 1e-6, 0.01, np.pi / 4.0, np.pi / 2.0, np.pi - 1e-6, np.pi]
    phis = [0.0, 0.37, 2.13]
    max_err = 0.0
    max_rel = 0.0
    all_finite = True
    for th in thetas:
        for ph in phis:
            got = ylm_all(lmax, th, ph)
            if not np.all(np.isfinite(got)):
                all_finite = False
                continue
            ref = _scipy_ylm_packed(lmax, th, ph)
            diff = np.abs(got - ref)
            max_err = max(max_err, float(np.max(diff)))
            max_rel = max(max_rel, float(np.max(diff / np.maximum(np.abs(ref), 1.0))))
    passed = all_finite and max_rel <= 1e-13
    return {
        "kernel": "ylm_all",
        "lmax": lmax,
        "all_finite": all_finite,
        "max_abs_err": max_err,
        "max_rel_err": max_rel,
        "tol": 1e-13,
        "passed": passed,
    }


def eval_sph_hankel1() -> dict[str, object]:
    """Verify complex spherical Hankel h_l^(1)(z) up to lmax=30."""
    lmax = 30
    zs = [12.0 + 0.0j, 25.0 + 1.5j, 40.0 + 3.0j]
    max_rel = 0.0
    all_finite = True
    for z in zs:
        got = sph_hankel1(lmax, z)
        if not np.all(np.isfinite(got)):
            all_finite = False
            continue
        ls = np.arange(lmax + 1)
        ref = spherical_jn(ls, z) + 1j * spherical_yn(ls, z)
        rel = float(np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1e-30)))
        max_rel = max(max_rel, rel)
    passed = all_finite and max_rel <= 1e-12
    return {
        "kernel": "sph_hankel1",
        "lmax": lmax,
        "all_finite": all_finite,
        "max_rel_err": max_rel,
        "tol": 1e-12,
        "passed": passed,
    }


def eval_wigner_d() -> dict[str, object]:
    """Verify Wigner small-d unitarity, identity at beta=0, and group composition up to l=20."""
    max_unitarity = 0.0
    max_group = 0.0
    max_id = 0.0
    b1, b2 = 0.43, 0.91
    for l_val in [0, 1, 2, 5, 10, 20]:
        eye = np.eye(2 * l_val + 1)
        d0 = wigner_d(l_val, 0.0)
        d1 = wigner_d(l_val, b1)
        d2 = wigner_d(l_val, b2)
        d12 = wigner_d(l_val, b1 + b2)
        max_id = max(max_id, float(np.max(np.abs(d0 - eye))))
        max_unitarity = max(max_unitarity, float(np.max(np.abs(d1.T @ d1 - eye))))
        max_group = max(max_group, float(np.max(np.abs(d1 @ d2 - d12))))
    passed = bool(max(max_id, max_unitarity, max_group) <= 1e-13)
    return {
        "kernel": "wigner_d",
        "lmax": 20,
        "max_identity_err": max_id,
        "max_unitarity_err": max_unitarity,
        "max_group_err": max_group,
        "tol": 1e-13,
        "passed": passed,
    }


def eval_gaunt() -> dict[str, object]:
    """Verify Gaunt integrals against Wigner 3j and Gauss-Legendre quadrature up to L=30."""
    cases = [
        (0, 0, 0, 0, 0, 0),
        (1, 0, 1, 0, 0, 0),
        (2, 1, 1, 0, 1, 1),
        (3, -1, 2, 1, 1, -2),
        (10, 3, 6, 1, 4, 2),
        (20, -4, 12, -2, 8, -2),
        (30, 5, 16, 2, 14, 3),
        # Forbidden cases
        (2, 1, 1, 0, 1, 0),
        (3, 0, 2, 0, 2, 0),
    ]
    max_err = 0.0
    for l1, m1, l2, m2, l3, m3 in cases:
        got = gaunt(l1, m1, l2, m2, l3, m3)
        if m1 != m2 + m3 or (l1 + l2 + l3) % 2 != 0:
            ref = 0.0
        else:
            # Independent 64-pt Gauss-Legendre quadrature using SciPy sph_harm_y
            nodes, weights = np.polynomial.legendre.leggauss(64)
            thetas = np.arccos(nodes)
            y1 = sph_harm_y(l1, m1, thetas, 0.0)
            y2 = sph_harm_y(l2, m2, thetas, 0.0)
            y3 = sph_harm_y(l3, m3, thetas, 0.0)
            ref = float(np.real(2.0 * np.pi * np.sum(weights * np.conj(y1) * y2 * y3)))
        max_err = max(max_err, abs(got - ref))

    # Also verify small-l Gaunt matches Wigner-3j analytic formula
    g_3j = (
        np.sqrt((2 * 3 + 1) * (2 * 2 + 1) * (2 * 1 + 1) / (4.0 * np.pi))
        * ((-1) ** (-1))
        * wigner_3j(3, 2, 1, 0, 0, 0)
        * wigner_3j(3, 2, 1, 1, 1, -2)
    )
    err_3j = abs(gaunt(3, -1, 2, 1, 1, -2) - g_3j)
    max_err = max(max_err, err_3j)

    passed = bool(max_err <= 1e-13)
    return {
        "kernel": "gaunt",
        "lmax": 30,
        "max_abs_err": float(max_err),
        "wigner_3j_err": float(err_3j),
        "tol": 1e-13,
        "passed": passed,
    }


def eval_snell() -> dict[str, object]:
    """Verify Snell refraction identity and inner-potential limit."""
    th = float(np.deg2rad(45.0))
    err_zero = abs(snell_refract(th, 1000.0, 0.0) - th)
    th_int = snell_refract(th, 1000.0, 10.0)
    lhs = float(np.sin(th_int))
    rhs = float(np.sqrt(1000.0 / 1010.0) * np.sin(th))
    err_snell = abs(lhs - rhs)
    max_err = float(max(err_zero, err_snell))
    return {
        "kernel": "snell_refract",
        "max_abs_err": max_err,
        "tol": 1e-15,
        "passed": bool(max_err <= 1e-15),
    }


def run_e1() -> dict[str, object]:
    """Run all E1 math kernel evaluations."""
    checks = [eval_ylm(), eval_sph_hankel1(), eval_wigner_d(), eval_gaunt(), eval_snell()]
    return {
        "tier": "E1",
        "name": "math_kernels",
        "passed": all(bool(c["passed"]) for c in checks),
        "checks": checks,
    }
