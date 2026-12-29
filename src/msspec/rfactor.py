"""Vectorized curve-comparison R-factors and error metrics."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _pair(exp: ArrayLike, calc: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    e = np.asarray(exp, dtype=np.float64)
    c = np.asarray(calc, dtype=np.float64)
    if e.shape != c.shape:
        raise ValueError(f"Shape mismatch: {e.shape} vs {c.shape}")
    if e.size == 0:
        raise ValueError("Input arrays cannot be empty")
    return e, c


def l2_rel_err(ref: ArrayLike, test: ArrayLike) -> float:
    """Return ``||test - ref||_2 / ||ref||_2``."""
    r, t = _pair(ref, test)
    denom = float(np.linalg.norm(r))
    if denom == 0.0:
        return float(np.linalg.norm(t))
    return float(np.linalg.norm(t - r) / denom)


def max_rel_err(ref: ArrayLike, test: ArrayLike, floor: float = 1e-15) -> float:
    """Return ``max(|test - ref| / max(|ref|, floor))``."""
    r, t = _pair(ref, test)
    return float(np.max(np.abs(t - r) / np.maximum(np.abs(r), floor)))


def pearson_r(exp: ArrayLike, calc: ArrayLike) -> float:
    """Return Pearson linear correlation coefficient."""
    e, c = _pair(exp, calc)
    e0 = e - np.mean(e)
    c0 = c - np.mean(c)
    denom = float(np.linalg.norm(e0) * np.linalg.norm(c0))
    if denom == 0.0:
        return 0.0
    return float(np.dot(e0, c0) / denom)


def r1(exp: ArrayLike, calc: ArrayLike) -> float:
    """Return Van Hove ``R_1`` factor with optimal linear scale."""
    e, c = _pair(exp, calc)
    denom = float(np.sum(np.abs(e)))
    if denom == 0.0:
        return 0.0
    c_denom = float(np.sum(np.abs(c)))
    scale = (denom / c_denom) if c_denom > 0.0 else 1.0
    return float(np.sum(np.abs(e - scale * c)) / denom)


def r2(exp: ArrayLike, calc: ArrayLike) -> float:
    """Return normalized squared residual ``R_2`` factor."""
    e, c = _pair(exp, calc)
    denom = float(np.sum(e * e))
    if denom == 0.0:
        return 0.0
    c_denom = float(np.sum(c * c))
    scale = (float(np.dot(e, c)) / c_denom) if c_denom > 0.0 else 1.0
    return float(np.sum((e - scale * c) ** 2) / denom)


def r_pendry(
    x: ArrayLike,
    exp: ArrayLike,
    calc: ArrayLike,
    v0i: float = 4.0,
) -> float:
    """Return Pendry reliability factor ``R_P`` on grid ``x`` with broadening ``v0i``."""
    gx = np.asarray(x, dtype=np.float64)
    e, c = _pair(exp, calc)
    if gx.shape != e.shape or gx.size < 3:
        raise ValueError("x must match exp/calc shape and contain at least 3 points")

    de = np.gradient(e, gx)
    dc = np.gradient(c, gx)
    with np.errstate(divide="ignore", invalid="ignore"):
        le = np.where(np.abs(e) > 1e-30, de / e, 0.0)
        lc = np.where(np.abs(c) > 1e-30, dc / c, 0.0)
    ye = le / (1.0 + v0i * v0i * le * le)
    yc = lc / (1.0 + v0i * v0i * lc * lc)
    denom = float(np.trapezoid(ye * ye + yc * yc, gx))
    if denom == 0.0:
        return 0.0
    return float(np.trapezoid((ye - yc) ** 2, gx) / denom)


def r_zanazzi_jona(x: ArrayLike, exp: ArrayLike, calc: ArrayLike) -> float:
    """Return simplified Zanazzi-Jona derivative-based reliability factor."""
    gx = np.asarray(x, dtype=np.float64)
    e, c = _pair(exp, calc)
    if gx.shape != e.shape or gx.size < 3:
        raise ValueError("x must match exp/calc shape and contain at least 3 points")

    e1 = np.gradient(e, gx)
    c1 = np.gradient(c, gx)
    e2 = np.gradient(e1, gx)
    c2 = np.gradient(c1, gx)
    eps = max(float(np.max(np.abs(e1))), 1e-30)
    w = np.abs(e2) / (np.abs(e1) + eps)
    denom = float(np.trapezoid(e1 * e1, gx))
    if denom == 0.0:
        return 0.0
    c_denom = float(np.trapezoid(c1 * c1, gx))
    scale = (float(np.trapezoid(e1 * c1, gx)) / c_denom) if c_denom > 0.0 else 1.0
    return float(np.trapezoid(w * np.abs(e2 - scale * c2), gx) / (denom * 0.027))
