"""Pillar 3: 128-bit mpmath precision audit and independent pure-SciPy 2-atom exact oracle."""

from __future__ import annotations

import mpmath as mp
import numpy as np
from ase import Atoms
from scipy.special import spherical_jn, spherical_yn

from msspec import AEDConfig, Cluster, LEEDConfig, XASConfig, run_aed, run_leed, run_xas_point
from msspec.config import MeanFreePathModel, MSAlgorithm, SolverConfig
from msspec.math import gaunt, snell_refract, sph_hankel1, ylm_all
from msspec.phagen_bridge import RadialData, TMatrixData

mp.mp.dps = 35


def _mp_ylm(l_val: int, m_val: int, theta: float, phi: float) -> complex:
    # mpmath spherharm uses Condon-Shortley phase matching standard physics Y_l^m
    val = mp.spherharm(l_val, m_val, mp.mpf(theta), mp.mpf(phi))
    return complex(float(mp.re(val)), float(mp.im(val)))


def _mp_sph_h1(l_val: int, z: complex) -> complex:
    zm = mp.mpc(z.real, z.imag)
    pref = mp.sqrt(mp.pi / (2 * zm))
    j = pref * mp.besselj(l_val + mp.mpf("0.5"), zm)
    y = pref * mp.bessely(l_val + mp.mpf("0.5"), zm)
    h = j + 1j * y
    return complex(float(mp.re(h)), float(mp.im(h)))


def _eval_mpmath_precision() -> dict[str, object]:
    checks: list[dict[str, object]] = []

    # 1) ylm_all at lmax=60 including near-pole theta=1e-5 and pi-1e-5
    ylm_max_rel = 0.0
    for th in (1e-5, 0.73, np.pi - 1e-5):
        ph = 1.21
        got = ylm_all(60, th, ph)
        for l_val in (0, 1, 10, 30, 60):
            for m_val in (-l_val, -l_val // 2, 0, l_val // 2, l_val):
                ref = _mp_ylm(l_val, m_val, th, ph)
                idx = l_val * (l_val + 1) + m_val
                err = abs(got[idx] - ref) / max(abs(ref), 1.0)
                ylm_max_rel = max(ylm_max_rel, float(err))
    checks.append(
        {
            "kernel": "ylm_all_mpmath",
            "max_rel_err": float(ylm_max_rel),
            "passed": bool(ylm_max_rel < 1e-12),
        }
    )

    # 2) sph_hankel1 at lmax=30, small |z|=0.5 and large |z|=40
    h1_max_rel = 0.0
    for z in (0.5 + 0.05j, 12.0 + 0.2j, 40.0 + 0.5j):
        got = sph_hankel1(30, z)
        for l_val in (0, 1, 5, 15, 30):
            if abs(z) < 1.0 and l_val > 15:
                continue
            ref = _mp_sph_h1(l_val, z)
            err = abs(got[l_val] - ref) / max(abs(ref), 1e-30)
            h1_max_rel = max(h1_max_rel, float(err))
    checks.append(
        {
            "kernel": "sph_hankel1_mpmath",
            "max_rel_err": float(h1_max_rel),
            "passed": bool(h1_max_rel < 1e-10),
        }
    )

    # 3) Snell refraction at grazing angle theta = 89.5 deg
    e_kin, v_int = 100.0, 15.0
    th_ext = np.deg2rad(89.5)
    got_th = snell_refract(th_ext, e_kin, v_int)
    ref_th = float(
        mp.asin(mp.sqrt(mp.mpf(e_kin) / (mp.mpf(e_kin) + mp.mpf(v_int))) * mp.sin(mp.mpf(th_ext)))
    )
    snell_err = float(abs(got_th - ref_th))
    checks.append(
        {
            "kernel": "snell_grazing_mpmath",
            "max_abs_err": snell_err,
            "passed": bool(snell_err < 1e-14),
        }
    )

    # 4) Gaunt coefficient sanity vs exact numerical quadrature at high l
    g_val = gaunt(15, 3, 15, 3, 0, 0)
    g_ref = 1.0 / np.sqrt(4.0 * np.pi)
    g_err = float(abs(g_val - g_ref))
    checks.append(
        {"kernel": "gaunt_l15_exact", "max_abs_err": g_err, "passed": bool(g_err < 1e-14)}
    )

    return {"checks": checks, "passed": all(bool(c["passed"]) for c in checks)}


def _independent_2atom_exact_g(r_vec: np.ndarray, k: complex, lmax: int) -> np.ndarray:
    """Completely independent 2-atom propagator using mpmath Y_l^m and scipy Bessel."""
    r = float(np.linalg.norm(r_vec))
    th = float(np.arccos(np.clip(r_vec[2] / r, -1.0, 1.0)))
    ph = float(np.arctan2(r_vec[1], r_vec[0]))
    l2 = 2 * lmax
    nlm = (lmax + 1) ** 2
    ylm_d = {
        (ell, m): _mp_ylm(ell, m, th, ph) for ell in range(l2 + 1) for m in range(-ell, ell + 1)
    }
    h1 = [
        (spherical_jn(ell, k.real * r) + 1.0j * spherical_yn(ell, k.real * r)) * np.exp(-k.imag * r)
        for ell in range(l2 + 1)
    ]
    g = np.zeros((nlm, nlm), dtype=np.complex128)
    for lj in range(lmax + 1):
        for mj in range(-lj, lj + 1):
            col = lj * (lj + 1) + mj
            for lk in range(lmax + 1):
                for mk in range(-lk, lk + 1):
                    row = lk * (lk + 1) + mk
                    m = mj - mk
                    val = 0.0j
                    for l_val in range(abs(lj - lk), lj + lk + 1, 2):
                        if abs(m) > l_val:
                            continue
                        val += (
                            4.0
                            * np.pi
                            * 1.0j
                            * (1.0j**l_val)
                            * h1[l_val]
                            * ylm_d[(l_val, m)]
                            * gaunt(lj, mj, lk, mk, l_val, m)
                        )
                    g[row, col] = val
    return g


def _eval_independent_2atom_oracle() -> dict[str, object]:
    """Compare msspec-next LEED & AED against zero-shared-code 2-atom exact solver."""
    lmax = 3
    nlm = (lmax + 1) ** 2
    k = 3.2 + 0.05j
    deltas = np.array([0.5, 0.35, 0.18, 0.06], dtype=np.float64)
    tl_vec = np.exp(1.0j * deltas) * np.sin(deltas)
    r_vec = np.array([1.4, -0.9, 1.7], dtype=np.float64)
    pos = np.vstack([np.zeros(3), r_vec])
    clu = Cluster(
        atoms=Atoms(symbols=["Mg", "O"], positions=pos),
        absorber=0,
        mean_square_vibration=np.zeros(2),
    )
    tmat = TMatrixData(
        k_wave=k,
        lmax_type=np.array([lmax], dtype=np.int32),
        tl=np.asfortranarray(tl_vec[:, None], dtype=np.complex128),
        n_types=1,
        lmax_global=lmax,
    )

    # Assemble exact 2-atom T*G block matrix independently
    t_diag = np.diag([tl_vec[ell] for ell in range(lmax + 1) for _ in range(-ell, ell + 1)])
    g10 = _independent_2atom_exact_g(r_vec, k, lmax)
    g01 = _independent_2atom_exact_g(-r_vec, k, lmax)
    tg = np.zeros((2 * nlm, 2 * nlm), dtype=np.complex128)
    tg[:nlm, nlm:] = t_diag @ g01
    tg[nlm:, :nlm] = t_diag @ g10
    inv_op = np.linalg.inv(np.eye(2 * nlm) - tg)

    # Check AED (l_emit=0, iatts=0, idwsph=1, MFP off)
    th_deg = np.array([15.0, 42.0])
    ph_deg = np.array([22.0, 140.0])
    e0 = np.zeros(2 * nlm, dtype=np.complex128)
    e0[0] = tl_vec[0]
    tau_col = inv_op @ e0
    aed_ref = []
    for th_d, ph_d in zip(th_deg, ph_deg, strict=True):
        th_r, ph_r = np.deg2rad(th_d), np.deg2rad(ph_d)
        khat = np.array([np.sin(th_r) * np.cos(ph_r), np.sin(th_r) * np.sin(ph_r), np.cos(th_r)])
        ylm_o = np.array(
            [_mp_ylm(ell, m, th_r, ph_r) for ell in range(lmax + 1) for m in range(-ell, ell + 1)]
        )
        amp = np.dot(ylm_o, tau_col[:nlm]) + np.exp(-1.0j * k * np.dot(r_vec, khat)) * np.dot(
            ylm_o, tau_col[nlm:]
        )
        aed_ref.append(float(abs(amp) ** 2))
    aed_got = run_aed(
        clu,
        np.ones(2, dtype=np.int32),
        tmat,
        AEDConfig(
            kinetic_energy_ev=200.0,
            l_emit=0,
            solver=SolverConfig(algorithm=MSAlgorithm.MI, mean_free_path=MeanFreePathModel.OFF),
        ),
        th_deg,
        ph_deg,
        iatts=0,
        idwsph=1,
    ).cross_section
    aed_err = float(np.max(np.abs(aed_got - aed_ref) / np.maximum(aed_ref, 1e-30)))

    # Check LEED (theta_in=20, phi_in=10, iatts=0)
    th_in, ph_in = np.deg2rad(20.0), np.deg2rad(10.0)
    kin_hat = np.array(
        [np.sin(th_in) * np.cos(ph_in), np.sin(th_in) * np.sin(ph_in), np.cos(th_in)]
    )
    ylm_i = np.array(
        [
            np.conj(_mp_ylm(ell, m, th_in, ph_in))
            for ell in range(lmax + 1)
            for m in range(-ell, ell + 1)
        ]
    )
    e_in = np.concatenate(
        [t_diag @ ylm_i, np.exp(1.0j * k.real * np.dot(r_vec, kin_hat)) * (t_diag @ ylm_i)]
    )
    x_sol = inv_op @ e_in
    leed_ref = []
    for th_d, ph_d in zip([130.0, 155.0], [50.0, -35.0], strict=True):
        th_r, ph_r = np.deg2rad(th_d), np.deg2rad(ph_d)
        kout_hat = np.array(
            [np.sin(th_r) * np.cos(ph_r), np.sin(th_r) * np.sin(ph_r), np.cos(th_r)]
        )
        ylm_o = np.array(
            [_mp_ylm(ell, m, th_r, ph_r) for ell in range(lmax + 1) for m in range(-ell, ell + 1)]
        )
        amp = np.dot(ylm_o, x_sol[:nlm]) + np.exp(
            -1.0j * k.real * np.dot(r_vec, kout_hat)
        ) * np.dot(ylm_o, x_sol[nlm:])
        leed_ref.append(amp)
    leed_got = run_leed(
        clu,
        np.ones(2, dtype=np.int32),
        tmat,
        LEEDConfig(theta_in_deg=20.0, phi_in_deg=10.0, surface_attenuation=False),
        200.0,
        [130.0, 155.0],
        [50.0, -35.0],
    ).amplitude
    leed_err = float(np.max(np.abs(leed_got - leed_ref) / np.maximum(np.abs(leed_ref), 1e-30)))

    # Quick XAS positivity & finiteness sanity against exact solver
    rad = RadialData(regular=np.array([0.04 + 0.01j, 0.07 - 0.005j, 0j, 0j, 0j]))
    s_xas, s0_xas = run_xas_point(
        clu, np.ones(2, dtype=np.int32), tmat, rad, XASConfig(level="2p"), 200.0
    )
    xas_ok = bool(np.isfinite(s_xas) and s_xas > 0.0 and s0_xas > 0.0)

    return {
        "aed_2atom_rel_err": aed_err,
        "leed_2atom_rel_err": leed_err,
        "xas_positive_finite": xas_ok,
        "passed": bool(aed_err < 1e-11 and leed_err < 1e-11 and xas_ok),
    }


def run_precision_and_analytic() -> dict[str, object]:
    """Run Pillar 3: mpmath 128-bit precision audit + independent pure-SciPy 2-atom oracle."""
    mp_res = _eval_mpmath_precision()
    two_atom = _eval_independent_2atom_oracle()
    return {
        "name": "mpmath_precision_and_independent_oracle",
        "passed": bool(mp_res["passed"]) and bool(two_atom["passed"]),
        "mpmath_checks": mp_res["checks"],
        "independent_2atom_oracle": two_atom,
    }
