"""Solid-harmonic, Gauss-Legendre Gaunt, and geometry helpers for O(1) adjoint PED."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.special import roots_legendre, sph_harm_y, spherical_jn, spherical_yn


def _m_sign(m: int) -> float:
    return -1.0 if (m < 0 and (abs(m) % 2) == 1) else 1.0


def _sph_hankel1_all(lmax: int, z: complex) -> NDArray[np.complex128]:
    ls = np.arange(lmax + 1, dtype=np.int64)
    return np.asarray(spherical_jn(ls, z) + 1j * spherical_yn(ls, z), dtype=np.complex128)


def _solid_harmonics_and_grad(
    lmax: int, r_vec: NDArray[np.float64]
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Compute homogeneous solid harmonics Y^s_{LM}(r) and exact pole-free grad Y^s_{LM}(r).

    Here ``Y^s_{LM}(r) = r^L * Y_L^M(r_hat)`` with Condon-Shortley phase matching
    ``scipy.special.sph_harm_y(L, M, theta, phi)``.
    Returns ``(ys, grad_ys)`` with shapes ``((lmax+1)^2,)`` and ``(3, (lmax+1)^2)``.
    """
    x, y, z = float(r_vec[0]), float(r_vec[1]), float(r_vec[2])
    r = float(np.sqrt(x * x + y * y + z * z))
    nlm = (lmax + 1) * (lmax + 1)
    ys = np.zeros(nlm, dtype=np.complex128)
    grad = np.zeros((3, nlm), dtype=np.complex128)

    ys[0] = 1.0 / np.sqrt(4.0 * np.pi)
    if lmax == 0:
        return ys, grad

    theta = float(np.arctan2(np.hypot(x, y), z))
    phi = float(np.arctan2(y, x))
    r_pow = 1.0
    for lv in range(1, lmax + 1):
        r_pow *= r
        for mv in range(-lv, lv + 1):
            idx = lv * (lv + 1) + mv
            ys[idx] = r_pow * complex(sph_harm_y(lv, mv, theta, phi))

    # Exact spherical-tensor gradient (Condon-Shortley phase, zero 1/sin(theta) or 1/r):
    #   d_z Y^s_{L,M}             = sqrt((2L+1)/(2L-1) * (L^2 - M^2))     * Y^s_{L-1, M}
    #   (d_x + i d_y) Y^s_{L,M}   = +sqrt((2L+1)/(2L-1) * (L-M)*(L-M-1)) * Y^s_{L-1, M+1}
    #   (d_x - i d_y) Y^s_{L,M}   = -sqrt((2L+1)/(2L-1) * (L+M)*(L+M-1)) * Y^s_{L-1, M-1}
    for lv in range(1, lmax + 1):
        fac_l = float(np.sqrt((2.0 * lv + 1.0) / (2.0 * lv - 1.0)))
        for mv in range(-lv, lv + 1):
            idx = lv * (lv + 1) + mv
            if abs(mv) <= lv - 1:
                idx0 = (lv - 1) * lv + mv
                grad[2, idx] = fac_l * np.sqrt(float(lv * lv - mv * mv)) * ys[idx0]
            dp = 0.0 + 0.0j
            dm = 0.0 + 0.0j
            if mv + 1 <= lv - 1:
                idx_p = (lv - 1) * lv + (mv + 1)
                dp = fac_l * np.sqrt(float((lv - mv) * (lv - mv - 1))) * ys[idx_p]
            if mv - 1 >= -(lv - 1):
                idx_m = (lv - 1) * lv + (mv - 1)
                dm = -fac_l * np.sqrt(float((lv + mv) * (lv + mv - 1))) * ys[idx_m]
            grad[0, idx] = 0.5 * (dp + dm)
            grad[1, idx] = -0.5j * (dp - dm)
    return ys, grad


@lru_cache(maxsize=16)
def _gl_gaunt_tables(
    lmax_g: int, pi_use: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Precompute exact Gauss-Legendre quadrature tables matching ``spec_propagator.f90``."""
    l2_max = 2 * lmax_g
    ng = 2 * lmax_g + 1
    nodes, weights = roots_legendre(ng)
    plm_q = np.zeros((ng, l2_max + 1, l2_max + 1), dtype=np.float64)
    sq4pi_inv = 1.0 / np.sqrt(4.0 * pi_use)
    for q in range(ng):
        x = float(nodes[q])
        sx = float(np.sqrt(max(0.0, 1.0 - x * x)))
        plm = np.zeros((l2_max + 1, l2_max + 1), dtype=np.float64)
        plm[0, 0] = sq4pi_inv
        for m in range(1, l2_max + 1):
            plm[m, m] = -np.sqrt((2.0 * m + 1.0) / (2.0 * m)) * sx * plm[m - 1, m - 1]
        for m in range(l2_max):
            plm[m + 1, m] = x * np.sqrt(2.0 * m + 3.0) * plm[m, m]
        for m in range(l2_max - 1):
            for lv in range(m + 2, l2_max + 1):
                fc = np.sqrt((4.0 * lv * lv - 1.0) / (lv * lv - m * m))
                fp = np.sqrt(((lv - 1.0) ** 2 - m * m) / (4.0 * (lv - 1.0) ** 2 - 1.0))
                plm[lv, m] = fc * (x * plm[lv - 1, m] - fp * plm[lv - 2, m])
        plm_q[q] = plm
    wplm = (2.0 * pi_use * weights[:, None, None]) * plm_q[:, : lmax_g + 1, : lmax_g + 1]
    return plm_q, wplm, nodes


def _contract_pair_kernel(
    coeff_lm: NDArray[np.complex128],
    lk_max: int,
    lj_max: int,
    plm_q: NDArray[np.float64],
    wplm: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """Contract ``F_{L,M}`` against Gaunt integrals for a pair ``(lk_max, lj_max)``."""
    ng = plm_q.shape[0]
    il_pair = lk_max + lj_max
    l2_max = plm_q.shape[1] - 1
    nlm_k = (lk_max + 1) * (lk_max + 1)
    nlm_j = (lj_max + 1) * (lj_max + 1)

    s_par = np.zeros((ng, 2 * l2_max + 1, 2), dtype=np.complex128)
    for lv in range(il_pair + 1):
        par = lv & 1
        for mv in range(-lv, lv + 1):
            am = abs(mv)
            idx = lv * (lv + 1) + mv
            s_par[:, mv + l2_max, par] += coeff_lm[idx] * plm_q[:, lv, am]

    g_mat = np.zeros((nlm_k, nlm_j), dtype=np.complex128)
    for lj in range(lj_max + 1):
        for mj in range(-lj, lj + 1):
            ij = lj * (lj + 1) + mj
            amj = abs(mj)
            smj = _m_sign(mj)
            wq = wplm[:, lj, amj]
            for lk in range(lk_max + 1):
                par = (lj + lk) & 1
                for mk in range(-lk, lk + 1):
                    ik = lk * (lk + 1) + mk
                    amk = abs(mk)
                    mv = mj - mk
                    sgn = smj * _m_sign(mk) * _m_sign(mv)
                    g_mat[ik, ij] = sgn * np.dot(wq * plm_q[:, lk, amk], s_par[:, mv + l2_max, par])
    return g_mat


def _build_pair_g_and_grad(
    r_vec: NDArray[np.float64],
    k_eff: complex,
    lk_max: int,
    lj_max: int,
    pi_use: float,
    plm_q: NDArray[np.float64],
    wplm: NDArray[np.float64],
    *,
    need_grad: bool = True,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128] | None]:
    """Build exact ``G^{kj}`` and optional pole-free ``dG^{kj} / dr_{kj}`` (3, nlm_k, nlm_j)."""
    r = float(np.linalg.norm(r_vec))
    if r <= 1e-12:
        raise ValueError("Coincident atoms encountered in adjoint propagator")
    il_pair = lk_max + lj_max
    k_re = float(k_eff.real)
    k_im = float(k_eff.imag)
    att = np.exp(-k_im * r) * (4.0 * pi_use) * 1j
    i_pow = np.array([1.0, 1j, -1.0, -1j], dtype=np.complex128)

    h1 = _sph_hankel1_all(il_pair + (1 if need_grad else 0), complex(k_re * r, 0.0))
    ys, grad_ys = _solid_harmonics_and_grad(il_pair, r_vec)

    nlm_lm = (il_pair + 1) * (il_pair + 1)
    f_lm = np.zeros(nlm_lm, dtype=np.complex128)
    df_lm = np.zeros((3, nlm_lm), dtype=np.complex128) if need_grad else None
    r_inv_l = 1.0
    for lv in range(il_pair + 1):
        pref_l = att * i_pow[lv & 3]
        g_l = pref_l * h1[lv] * r_inv_l
        dg_dr_over_r = 0.0 + 0.0j
        if need_grad and df_lm is not None:
            dg_dr_over_r = pref_l * (-(k_re * h1[lv + 1] + k_im * h1[lv]) * r_inv_l / r)
        s0 = lv * lv
        s1 = (lv + 1) * (lv + 1)
        f_lm[s0:s1] = g_l * ys[s0:s1]
        if need_grad and df_lm is not None:
            for c in range(3):
                df_lm[c, s0:s1] = (dg_dr_over_r * float(r_vec[c])) * ys[s0:s1] + g_l * grad_ys[
                    c, s0:s1
                ]
        r_inv_l /= r

    g_kj = _contract_pair_kernel(f_lm, lk_max, lj_max, plm_q, wplm)
    if not need_grad or df_lm is None:
        return g_kj, None
    dg_kj = np.empty((3, g_kj.shape[0], g_kj.shape[1]), dtype=np.complex128)
    for c in range(3):
        dg_kj[c] = _contract_pair_kernel(df_lm[c], lk_max, lj_max, plm_q, wplm)
    return g_kj, dg_kj


def _gaunt_coeff(l1: int, m1: int, l2: int, m2: int, l3: int, m3: int, pi_use: float) -> float:
    """Exact Gaunt integral ``int Y*_{l1,m1} Y_{l2,m2} Y_{l3,m3} dOmega``."""
    if m1 != m2 + m3 or l1 < abs(l2 - l3) or l1 > l2 + l3 or ((l1 + l2 + l3) & 1) == 1:
        return 0.0
    ng = max(l1 + l2 + l3, 2) + 2
    nodes, weights = roots_legendre(ng)
    thetas = np.arccos(nodes)
    y1 = np.conj(sph_harm_y(l1, m1, thetas, 0.0))
    y2 = sph_harm_y(l2, m2, thetas, 0.0)
    y3 = sph_harm_y(l3, m3, thetas, 0.0)
    return float(np.real(2.0 * pi_use * np.sum(weights * y1 * y2 * y3)))


def _build_e1_matrix(
    li: int,
    lf1: int,
    lf2: int,
    istep_lf: int,
    rad_minus: complex,
    rad_plus: complex,
    pi_use: float,
) -> dict[tuple[int, int, int], NDArray[np.complex128]]:
    """Scalar E1 matrix elements matching ``fortran/coupling/spec_dipole_scalar.f90``."""
    i_pow = [1.0 + 0j, 1j, -1.0 + 0j, -1j]
    fpi3 = (4.0 / 3.0) * pi_use
    koe1 = 0.5 * np.sqrt(1.5 / pi_use)
    koe2 = 0.5 * np.sqrt(3.0 / pi_use)
    ylm1 = {
        -1: np.array([koe1, -1j * koe1, 0.0], dtype=np.complex128),
        0: np.array([0.0, 0.0, koe2], dtype=np.complex128),
        1: np.array([-koe1, -1j * koe1, 0.0], dtype=np.complex128),
    }
    out: dict[tuple[int, int, int], NDArray[np.complex128]] = {}
    for lf in range(lf1, lf2 + 1, istep_lf):
        if abs(lf - li) != 1:
            continue
        rad = rad_minus if lf == li - 1 else rad_plus
        il_p = i_pow[lf & 3]
        for mi in range(-li, li + 1):
            for mf in range(-lf, lf + 1):
                md = mf - mi
                if abs(md) > 1:
                    continue
                gnt = _gaunt_coeff(lf, mf, li, mi, 1, md, pi_use)
                out[(mi, mf, lf)] = (fpi3 * gnt) * il_p * rad * np.conj(ylm1[md])
    return out


def _mfp_angstrom(imfp: int, e_kin: float, v_int: float, xmfp0: float) -> float:
    e_eff = max(e_kin + abs(v_int), 1.0)
    if imfp < 0:
        return 1.0e30
    if imfp == 0:
        return xmfp0
    if imfp == 1:
        a = max(xmfp0, 2.5)
        return a * (538.0 / (e_eff * e_eff) + 0.41 * np.sqrt(a * 0.1 * e_eff))
    return 1430.0 / (e_eff * e_eff) + 0.54 * np.sqrt(e_eff)


def _init_inc_beam(
    th_lum_deg: float,
    ph_lum_deg: float,
    th0_deg: float,
    ph0_deg: float,
    imod: int,
    deg2rad: float,
) -> NDArray[np.float64]:
    rth = th_lum_deg * deg2rad
    rph = ph_lum_deg * deg2rad
    bz = np.array([np.sin(rth) * np.cos(rph), np.sin(rth) * np.sin(rph), np.cos(rth)])
    if imod == 0:
        return bz
    rth0, rph0 = th0_deg * deg2rad, ph0_deg * deg2rad
    ct, st, cp, sp = np.cos(rth0), np.sin(rth0), np.cos(rph0), np.sin(rph0)
    rot = np.array(
        [
            [ct * cp * cp + sp * sp, ct * sp * cp - sp * cp, st * cp],
            [ct * sp * cp - sp * cp, ct * sp * sp + cp * cp, st * sp],
            [-st * cp, -st * sp, ct],
        ]
    )
    return rot @ bz


def _rotate_inc_beam(
    rth: float, rph: float, rth0: float, rph0: float, scan_is_theta: bool, lum0: NDArray[np.float64]
) -> NDArray[np.float64]:
    if scan_is_theta:
        axis = np.array([-np.sin(rph0), np.cos(rph0), 0.0])
        ang = rth - rth0
    else:
        axis = np.array([0.0, 0.0, 1.0])
        ang = rph - rph0
    ca, sa = np.cos(ang), np.sin(ang)
    return lum0 * ca + np.dot(axis, lum0) * (1.0 - ca) * axis + sa * np.cross(axis, lum0)


def _pol_vectors(ipol: int, th_lum: float, ph_lum: float) -> list[NDArray[np.complex128]]:
    ep = np.array(
        [np.cos(th_lum) * np.cos(ph_lum), np.cos(th_lum) * np.sin(ph_lum), -np.sin(th_lum)],
        dtype=np.complex128,
    )
    es = np.array([-np.sin(ph_lum), np.cos(ph_lum), 0.0], dtype=np.complex128)
    inv_sq2 = 1.0 / np.sqrt(2.0)
    if ipol == 2:
        return [inv_sq2 * (ep + 1j * es)]
    if ipol == -2:
        return [inv_sq2 * (ep - 1j * es)]
    if ipol == 1:
        return [ep]
    if ipol == -1:
        return [es]
    return [ep, es]
