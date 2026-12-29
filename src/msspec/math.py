"""High-level NumPy wrappers around the Fortran 2008+ math kernels."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from msspec._capi import get_capi

_ERROR_MESSAGES = {
    1: "Invalid argument passed to Fortran math kernel",
    2: "Memory allocation failed in Fortran math kernel",
    3: "Numerical domain or convergence error in Fortran math kernel",
}


def _check_ierr(ierr: int, fn_name: str) -> None:
    if ierr != 0:
        msg = _ERROR_MESSAGES.get(ierr, f"Unknown error code {ierr}")
        raise ValueError(f"{fn_name} failed (ierr={ierr}): {msg}")


def ylm_all(lmax: int, theta: float, phi: float) -> NDArray[np.complex128]:
    """Compute spherical harmonics Y_l^m(theta, phi) up to degree ``lmax``.

    Uses the Condon-Shortley phase matching ``scipy.special.sph_harm_y(l, m, theta, phi)``.
    Output is flat-packed with index ``lm = l * (l + 1) + m``.

    Parameters
    ----------
    lmax : int
        Maximum angular momentum quantum number (``>= 0``).
    theta : float
        Polar angle in radians.
    phi : float
        Azimuthal angle in radians.

    Returns
    -------
    NDArray[np.complex128]
        Array of length ``(lmax + 1) ** 2``.
    """
    if lmax < 0:
        raise ValueError(f"lmax must be >= 0, got {lmax}")
    capi = get_capi()
    out = np.empty((lmax + 1) ** 2, dtype=np.complex128, order="F")
    ptr = capi.ffi.cast("double _Complex *", out.ctypes.data)
    ierr = int(capi.lib.msspec_ylm_all(lmax, float(theta), float(phi), ptr))
    _check_ierr(ierr, "msspec_ylm_all")
    return out


def sph_hankel1(lmax: int, z: complex) -> NDArray[np.complex128]:
    """Compute spherical Hankel functions of the first kind h_l^(1)(z).

    Parameters
    ----------
    lmax : int
        Maximum angular momentum quantum number (``>= 0``).
    z : complex
        Complex argument (``z != 0``).

    Returns
    -------
    NDArray[np.complex128]
        Array of length ``lmax + 1``.
    """
    if lmax < 0:
        raise ValueError(f"lmax must be >= 0, got {lmax}")
    capi = get_capi()
    out = np.empty(lmax + 1, dtype=np.complex128, order="F")
    ptr = capi.ffi.cast("double _Complex *", out.ctypes.data)
    z_c = complex(z)
    ierr = int(capi.lib.msspec_sph_hankel1(lmax, z_c.real, z_c.imag, ptr))
    _check_ierr(ierr, "msspec_sph_hankel1")
    return out


def wigner_d(l_val: int, beta: float) -> NDArray[np.float64]:
    """Compute the real Wigner small-d matrix d^l_{m',m}(beta).

    Rows and columns correspond to ``m = -l_val .. +l_val``.
    """
    if l_val < 0:
        raise ValueError(f"l_val must be >= 0, got {l_val}")
    n = 2 * l_val + 1
    capi = get_capi()
    out_f = np.empty((n, n), dtype=np.float64, order="F")
    ptr = capi.ffi.cast("double *", out_f.ctypes.data)
    ierr = int(capi.lib.msspec_wigner_d(l_val, float(beta), ptr))
    _check_ierr(ierr, "msspec_wigner_d")
    return np.ascontiguousarray(out_f)


def wigner_3j(l1: int, l2: int, l3: int, m1: int, m2: int, m3: int) -> float:
    """Compute the Wigner 3j symbol ``(l1 l2 l3 / m1 m2 m3)``."""
    capi = get_capi()
    return float(capi.lib.msspec_wigner_3j(l1, l2, l3, m1, m2, m3))


def gaunt(l1: int, m1: int, l2: int, m2: int, l3: int, m3: int) -> float:
    """Compute the Gaunt integral ``int Y_{l1,m1}^* Y_{l2,m2} Y_{l3,m3} dOmega``."""
    capi = get_capi()
    return float(capi.lib.msspec_gaunt(l1, m1, l2, m2, l3, m3))


def snell_refract(theta_ext: float, e_kin: float, v_int: float) -> float:
    """Refract external polar angle (radians) across inner potential ``v_int`` (eV)."""
    capi = get_capi()
    out = capi.ffi.new("double *")
    ierr = int(capi.lib.msspec_snell_refract(float(theta_ext), float(e_kin), float(v_int), out))
    _check_ierr(ierr, "msspec_snell_refract")
    return float(out[0])
