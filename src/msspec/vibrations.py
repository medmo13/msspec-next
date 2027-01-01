"""Debye-Waller MSD calculation and thermally averaged T-matrix convolution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from msspec.cluster import Cluster
    from msspec.config import VibrationalConfig


def debye_mean_square_displacement(
    atomic_numbers: Any,
    temperature_k: float,
    debye_temperature_k: float,
) -> NDArray[np.float64]:
    """Compute 1D Cartesian Debye mean-square displacement ``<u_x^2>`` (Å²).

    Evaluates:
        <u_x^2> = (3 hbar^2 / (M k_B Theta_D))
                  * [1/4 + (T/Theta_D)^2 * int_0^{Theta_D/T} x/(e^x - 1) dx]
    with exact zero-point value ``1/4`` at ``T = 0`` and ``0.0`` for empty spheres (``Z = 0``).
    """
    from ase.data import atomic_masses
    from scipy.integrate import quad

    if temperature_k < 0.0:
        raise ValueError(f"temperature_k must be >= 0, got {temperature_k}")
    if debye_temperature_k <= 0.0:
        raise ValueError(f"debye_temperature_k must be > 0, got {debye_temperature_k}")

    z_arr = np.asarray(atomic_numbers, dtype=np.int32)
    hbar_j_s = 1.054571817e-34
    k_b_j_k = 1.380649e-23
    amu_kg = 1.66053906660e-27
    pref_ang2_k = (3.0 * hbar_j_s * hbar_j_s / (amu_kg * k_b_j_k)) * 1.0e20

    if temperature_k == 0.0:
        bracket = 0.25
    else:
        y = float(debye_temperature_k) / float(temperature_k)
        upper = min(y, 700.0)
        integral, _ = quad(
            lambda x: x / float(np.expm1(x)) if x > 1e-12 else 1.0,
            0.0,
            upper,
            epsabs=1e-12,
            epsrel=1e-12,
            limit=200,
        )
        bracket = 0.25 + (1.0 / (y * y)) * float(integral)

    out = np.zeros(z_arr.shape, dtype=np.float64)
    for idx in np.ndindex(z_arr.shape):
        z_val = int(z_arr[idx])
        if z_val > 0:
            mass_amu = float(atomic_masses[z_val])
            out[idx] = (pref_ang2_k / (mass_amu * float(debye_temperature_k))) * bracket
    return out


def average_tmatrix_debye_waller(
    tl: NDArray[np.complex128],
    lmax_type: NDArray[np.int32],
    k_wave: complex,
    uj2_type: NDArray[np.float64],
    *,
    is_dirac: bool = False,
) -> NDArray[np.complex128]:
    """Compute thermally averaged T-matrix via Pendry / MsSpec ``DWSPH`` convolution."""
    from scipy.special import ive

    from msspec.math import gaunt

    tl_out = np.array(tl, dtype=np.complex128, order="F", copy=True)
    k2_abs = float(abs(k_wave * k_wave))
    n_types = int(lmax_type.size)
    pi4 = 4.0 * np.pi

    def _exp_i_sph(ell2: int, x: float) -> float:
        return float(ive(ell2 + 0.5, x) * np.sqrt(np.pi / (2.0 * x)))

    def _build_kernel(lm: int, x: float) -> NDArray[np.float64]:
        kmat = np.zeros((lm + 1, lm + 1), dtype=np.float64)
        exp_i = [_exp_i_sph(l2, x) for l2 in range(2 * lm + 1)]
        for ell in range(lm + 1):
            xl = float(2 * ell + 1)
            for l1 in range(lm + 1):
                xl1 = float(2 * l1 + 1)
                acc = 0.0
                for l2 in range(abs(l1 - ell), l1 + ell + 1, 2):
                    xl2 = float(2 * l2 + 1)
                    coef = float(np.sqrt(pi4 * xl1 * xl2 / xl))
                    acc += coef * gaunt(ell, 0, l1, 0, l2, 0) * exp_i[l2]
                kmat[ell, l1] = acc
        return kmat

    for ityp in range(n_types):
        x = k2_abs * max(0.0, float(uj2_type[ityp]))
        if x <= 1e-10:
            continue
        lm = int(lmax_type[ityp])
        if lm < 0:
            continue
        kmat = _build_kernel(lm, x)
        if is_dirac:
            t_minus = np.array(
                [tl[0, ityp]] + [tl[2 * ell - 1, ityp] for ell in range(1, lm + 1)],
                dtype=np.complex128,
            )
            t_plus = np.array(
                [tl[0, ityp]] + [tl[2 * ell, ityp] for ell in range(1, lm + 1)],
                dtype=np.complex128,
            )
            avg_m = kmat @ t_minus
            avg_p = kmat @ t_plus
            tl_out[0, ityp] = 0.5 * (avg_m[0] + avg_p[0])
            for ell in range(1, lm + 1):
                tl_out[2 * ell - 1, ityp] = avg_m[ell]
                tl_out[2 * ell, ityp] = avg_p[ell]
        else:
            tl_out[: lm + 1, ityp] = kmat @ tl[: lm + 1, ityp]

    return np.asfortranarray(tl_out, dtype=np.complex128)


def resolve_vibrations(
    cluster: Cluster,
    atom_types_1based: NDArray[np.int32],
    vib_cfg: VibrationalConfig,
    tmat_arr: NDArray[np.complex128],
    lmax_type: NDArray[np.int32],
    k_wave: complex,
    idwsph: int,
    *,
    is_dirac: bool,
) -> tuple[NDArray[np.float64], NDArray[np.complex128], int]:
    """Resolve ``uj2``, thermally averaged T-matrix, and effective ``idwsph`` flag."""
    n_atoms = len(cluster)
    if vib_cfg.mode == "off":
        return np.zeros(n_atoms, dtype=np.float64), tmat_arr, int(idwsph)

    if cluster.mean_square_vibration is not None:
        base_uj2 = np.ascontiguousarray(cluster.mean_square_vibration, dtype=np.float64)
    elif vib_cfg.use_debye_model:
        base_uj2 = np.ascontiguousarray(
            debye_mean_square_displacement(
                cluster.atoms.get_atomic_numbers(),
                vib_cfg.temperature_k,
                vib_cfg.debye_temperature_k,
            ),
            dtype=np.float64,
        )
    else:
        base_uj2 = np.zeros(n_atoms, dtype=np.float64)

    uj2_scaled = np.ascontiguousarray(base_uj2 * float(vib_cfg.vibration_scaling), dtype=np.float64)
    if vib_cfg.mode == "averaged_tl":
        n_types = int(lmax_type.size)
        uj2_type = np.zeros(n_types, dtype=np.float64)
        for ityp in range(n_types):
            mask = atom_types_1based == (ityp + 1)
            if np.any(mask):
                uj2_type[ityp] = float(np.mean(uj2_scaled[mask]))
        tl_avg = average_tmatrix_debye_waller(
            tmat_arr, lmax_type, k_wave, uj2_type, is_dirac=is_dirac
        )
        return np.zeros(n_atoms, dtype=np.float64), tl_avg, 1
    return uj2_scaled, tmat_arr, int(idwsph)
