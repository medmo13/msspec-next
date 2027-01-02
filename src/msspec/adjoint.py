"""O(1) adjoint geometry gradients for scalar multiple-scattering PED."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import lu_factor, lu_solve
from scipy.special import sph_harm_y

from msspec._adjoint_math import (
    _build_e1_matrix,
    _build_pair_g_and_grad,
    _gl_gaunt_tables,
    _init_inc_beam,
    _mfp_angstrom,
    _pol_vectors,
    _rotate_inc_beam,
)
from msspec._adjoint_math import (
    _solid_harmonics_and_grad as _solid_harmonics_and_grad,
)
from msspec._common import mfp_code
from msspec.cluster import Cluster
from msspec.config import ParityMode, PEDConfig, resolve_ipotc
from msspec.data import parse_level
from msspec.phagen_bridge import RadialData, TMatrixData

_CODATA_ALPHA_FS = 7.2973525693e-3
_LEGACY_PI = 3.141593
_LEGACY_DEG2RAD = 0.017453
_LEGACY_ALPHA_FS = 0.007297


@dataclass(frozen=True, slots=True)
class AdjointPEDResult:
    """Result from :func:`adjoint_ped_loss_and_grad`."""

    loss: float
    grad_coords: NDArray[np.float64]  # shape (N, 3)
    direct_signal: NDArray[np.float64]
    cross_section: NDArray[np.float64]


def adjoint_ped_loss_and_grad(
    cluster: Cluster,
    atom_types_1based: NDArray[np.int32],
    tmatrix: TMatrixData,
    radial: RadialData,
    config: PEDConfig,
    theta_deg: ArrayLike,
    phi_deg: ArrayLike,
    loss_fn: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]] | None = None,
    *,
    target_cross_section: ArrayLike | None = None,
    initl: int = 2,
    ipotc: int | None = None,
    z_surf: float | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    scan_is_theta: bool = True,
) -> AdjointPEDResult:
    """Compute scalar PED cross section, loss, and exact ``O(1)`` adjoint coordinate gradients.

    Solves ``(I - T G) tau = T_abs`` and ``(I - T G)^H lam = dL/dtau*`` using ONE
    LU factorization regardless of atom count ``N``, yielding exact ``dL/dR_j`` for
    all ``3N`` coordinates simultaneously.
    """
    th = np.ascontiguousarray(theta_deg, dtype=np.float64)
    ph = np.ascontiguousarray(phi_deg, dtype=np.float64)
    if th.shape != ph.shape or th.ndim != 1 or th.size == 0:
        raise ValueError("theta_deg and phi_deg must be non-empty 1D arrays of matching length")
    if (loss_fn is None) == (target_cross_section is None):
        raise ValueError("Provide exactly one of loss_fn or target_cross_section")

    coords = np.ascontiguousarray(cluster.atoms.get_positions(), dtype=np.float64)
    nat = len(cluster)
    abs_idx = int(cluster.absorber)
    atypes = np.ascontiguousarray(atom_types_1based, dtype=np.int32)
    uj2 = (
        np.zeros(nat, dtype=np.float64)
        if cluster.mean_square_vibration is None
        else np.ascontiguousarray(cluster.mean_square_vibration, dtype=np.float64)
    )
    z_s = float(np.max(coords[:, 2])) if z_surf is None else float(z_surf)

    legacy = config.solver.parity_mode == ParityMode.LEGACY_COMPAT
    pi_use = _LEGACY_PI if legacy else float(np.pi)
    deg2rad = _LEGACY_DEG2RAD if legacy else float(np.pi / 180.0)
    alpha_use = _LEGACY_ALPHA_FS if legacy else _CODATA_ALPHA_FS

    ipotc_use = resolve_ipotc(ipotc, config.tmatrix.exchange_correlation)
    imfp = mfp_code(config.solver.mean_free_path)
    xmfp0 = 15.0 if config.solver.mfp_ang is None else float(config.solver.mfp_ang)
    xmfp = _mfp_angstrom(
        imfp, config.kinetic_energy_ev, config.muffin_tin.interstitial_potential_ev, xmfp0
    )
    gamma_att = 0.5 / xmfp
    k_eff = complex(tmatrix.k_wave) + (1j * gamma_att if ipotc_use == 0 else 0.0j)
    vkr = float(k_eff.real)
    k2_abs = float(abs(k_eff * k_eff))
    cfm = 8.0 * pi_use * config.source.photon_energy_ev * alpha_use

    _, li, _, _ = parse_level(config.level)
    istep_lf = abs(int(initl))
    if initl == -1:
        lf1, lf2 = max(0, li - 1), max(0, li - 1)
    elif initl == 1:
        lf1, lf2 = li + 1, li + 1
    else:
        lf1, lf2 = max(0, li - 1), li + 1
        istep_lf = 2 if li > 0 else 1

    rad_minus = complex(radial.regular[0]) if li > 0 else 0.0j
    rad_plus = complex(radial.regular[1])
    mlfli = _build_e1_matrix(li, lf1, lf2, istep_lf, rad_minus, rad_plus, pi_use)

    pol_map = {
        "none": 0,
        "linear_qoz": 1,
        "linear_xoy": -1,
        "circular_left": 2,
        "circular_right": -2,
    }
    ipol = pol_map[config.source.polarization.value]
    imod = 1 if config.detector.rotate_sample else 0

    offsets = np.zeros(nat + 1, dtype=np.int64)
    for j in range(nat):
        lm_j = int(tmatrix.lmax_type[int(atypes[j]) - 1])
        offsets[j + 1] = offsets[j] + (lm_j + 1) * (lm_j + 1)
    n_tot = int(offsets[nat])

    lmax_g = int(tmatrix.lmax_global)
    plm_q, wplm, _ = _gl_gaunt_tables(lmax_g, pi_use)

    # Diagonal T vector
    t_diag = np.zeros(n_tot, dtype=np.complex128)
    for j in range(nat):
        jt = int(atypes[j]) - 1
        lm_j = int(tmatrix.lmax_type[jt])
        o = int(offsets[j])
        for lv in range(lm_j + 1):
            t_diag[o + lv * lv : o + (lv + 1) * (lv + 1)] = complex(tmatrix.tl[lv, jt])

    # Assemble M = I - T G and store dG/dr_{kj} for unordered pairs (j < k)
    m_mat = np.eye(n_tot, dtype=np.complex128)
    pair_dg: dict[tuple[int, int], NDArray[np.complex128]] = {}
    for j in range(nat - 1):
        lj_max = int(tmatrix.lmax_type[int(atypes[j]) - 1])
        oj0, oj1 = int(offsets[j]), int(offsets[j + 1])
        for k in range(j + 1, nat):
            lk_max = int(tmatrix.lmax_type[int(atypes[k]) - 1])
            ok0, ok1 = int(offsets[k]), int(offsets[k + 1])
            r_kj = coords[k] - coords[j]
            g_kj, dg_kj = _build_pair_g_and_grad(r_kj, k_eff, lk_max, lj_max, pi_use, plm_q, wplm)
            assert dg_kj is not None
            # Inversion/time-reversal symmetry: G^{jk}_{lj,-mj; lk,-mk} = (-1)^{lj+lk+mj+mk} G^{kj}
            swap_row = np.empty(oj1 - oj0, dtype=np.int64)
            swap_sgn_j = np.empty(oj1 - oj0, dtype=np.float64)
            for lj in range(lj_max + 1):
                for mj in range(-lj, lj + 1):
                    swap_row[lj * (lj + 1) + mj] = lj * (lj + 1) - mj
                    swap_sgn_j[lj * (lj + 1) + mj] = -1.0 if ((lj + mj) & 1) else 1.0
            swap_col = np.empty(ok1 - ok0, dtype=np.int64)
            swap_sgn_k = np.empty(ok1 - ok0, dtype=np.float64)
            for lk in range(lk_max + 1):
                for mk in range(-lk, lk + 1):
                    swap_col[lk * (lk + 1) + mk] = lk * (lk + 1) - mk
                    swap_sgn_k[lk * (lk + 1) + mk] = -1.0 if ((lk + mk) & 1) else 1.0
            sgn_mat = swap_sgn_j[:, None] * swap_sgn_k[None, :]
            g_jk = (g_kj.T)[np.ix_(swap_row, swap_col)] * sgn_mat
            m_mat[ok0:ok1, oj0:oj1] = -t_diag[ok0:ok1, None] * g_kj
            m_mat[oj0:oj1, ok0:ok1] = -t_diag[oj0:oj1, None] * g_jk
            pair_dg[(j, k)] = dg_kj

    # Active emitter channels (columns of RHS)
    active_cols: list[int] = []
    for lf in range(lf1, lf2 + 1, istep_lf):
        for mf in range(-lf, lf + 1):
            active_cols.append(lf * (lf + 1) + mf)
    n_rhs = len(active_cols)
    o_abs = int(offsets[abs_idx])
    rhs = np.zeros((n_tot, n_rhs), dtype=np.complex128)
    for c_idx, lm_f in enumerate(active_cols):
        rhs[o_abs + lm_f, c_idx] = t_diag[o_abs + lm_f]

    # Single LU factorization for both forward and adjoint solves
    lu_piv = lu_factor(m_mat)
    tau = lu_solve(lu_piv, rhs)  # shape (n_tot, n_rhs)

    # Forward observable pass
    lum0 = _init_inc_beam(
        config.source.theta_deg,
        config.source.phi_deg,
        float(th[0]),
        float(ph[0]),
        imod,
        deg2rad,
    )
    direct_sig = np.zeros(th.size, dtype=np.float64)
    cross_sig = np.zeros(th.size, dtype=np.float64)
    col_pos = {lm_f: c_idx for c_idx, lm_f in enumerate(active_cols)}
    v_int = abs(config.muffin_tin.interstitial_potential_ev)
    z_surfe = max(0.0, z_s - float(coords[abs_idx, 2]))

    # Cache per-angle data for adjoint backprop
    angle_cache: list[
        tuple[
            NDArray[np.float64],
            NDArray[np.complex128],
            NDArray[np.complex128],
            NDArray[np.complex128],
            NDArray[np.float64],
            list[NDArray[np.complex128]],
            NDArray[np.complex128],
            NDArray[np.complex128],
            NDArray[np.complex128],
        ]
    ] = []

    for p_idx in range(th.size):
        rth_ext = float(th[p_idx]) * deg2rad
        rph_ext = float(ph[p_idx]) * deg2rad
        if v_int < 1e-3:
            rth_int = rth_ext
        else:
            s_val = np.sin(rth_ext) * np.sqrt(
                config.kinetic_energy_ev / (config.kinetic_energy_ev + v_int)
            )
            rth_int = float(np.arcsin(np.clip(s_val, -1.0, 1.0)))
        kdir = np.array(
            [np.sin(rth_int) * np.cos(rph_ext), np.sin(rth_int) * np.sin(rph_ext), np.cos(rth_int)]
        )
        dirlum = (
            _rotate_inc_beam(
                rth_ext,
                rph_ext,
                float(th[0]) * deg2rad,
                float(ph[0]) * deg2rad,
                scan_is_theta,
                lum0,
            )
            if imod == 1
            else lum0
        )
        th_lum = float(np.arccos(np.clip(dirlum[2], -1.0, 1.0)))
        ph_lum = float(np.arctan2(dirlum[1], dirlum[0]))
        pols = _pol_vectors(ipol, th_lum, ph_lum)

        nlm_g = (lmax_g + 1) * (lmax_g + 1)
        ylm = np.empty(nlm_g, dtype=np.complex128)
        for lv in range(lmax_g + 1):
            for mv in range(-lv, lv + 1):
                ylm[lv * (lv + 1) + mv] = complex(sph_harm_y(lv, mv, rth_int, rph_ext))

        att_se = np.exp(-z_surfe * gamma_att / max(abs(float(kdir[2])), 1e-3)) if iatts else 1.0
        att_m = np.empty(nat, dtype=np.complex128)
        d_att_dr = np.zeros((nat, 3), dtype=np.complex128)
        d_att_dabs = np.zeros(3, dtype=np.complex128)
        kz_safe = max(abs(float(kdir[2])), 1e-3)
        for j in range(nat):
            if j == abs_idx:
                att_m[j] = att_se
                if iatts and coords[j, 2] < z_s:
                    d_att_dr[j, 2] += att_se * (gamma_att / kz_safe)
                continue
            r_vec = coords[j] - coords[abs_idx]
            r_d = float(np.linalg.norm(r_vec))
            if r_d <= 1e-12:
                att_m[j] = att_se
                continue
            cs_th = float(np.dot(r_vec, kdir)) / r_d
            z_sj = max(0.0, z_s - float(coords[j, 2]))
            att_sj = np.exp(-z_sj * gamma_att / kz_safe) if iatts else 1.0
            dw_ter = np.exp(-k2_abs * float(uj2[j]) * (1.0 - cs_th)) if idwsph == 0 else 1.0
            ph_fac = np.exp(-1j * k_eff * float(np.dot(r_vec, kdir)))
            att_m[j] = (att_sj * dw_ter) * ph_fac
            # d(att_m[j]) / d(r_vec)
            grad_r = -1j * k_eff * kdir * att_m[j]
            if idwsph == 0 and float(uj2[j]) != 0.0:
                grad_cs = (kdir - cs_th * (r_vec / r_d)) / r_d
                grad_r += att_m[j] * (k2_abs * float(uj2[j])) * grad_cs
            d_att_dr[j] = grad_r
            d_att_dabs -= grad_r
            if iatts and coords[j, 2] < z_s:
                d_att_dr[j, 2] += att_m[j] * (gamma_att / kz_safe)

        # Build detector weight vector y_det (n_tot,)
        y_det = np.zeros(n_tot, dtype=np.complex128)
        for j in range(nat):
            oj0, oj1 = int(offsets[j]), int(offsets[j + 1])
            y_det[oj0:oj1] = ylm[: oj1 - oj0] * att_m[j]

        bl = y_det @ tau  # shape (n_rhs,)
        al = np.array(
            [ylm[lm_f] * att_se * t_diag[o_abs + lm_f] for lm_f in active_cols],
            dtype=np.complex128,
        )

        # Dipole contractions & intensities
        s_dir = 0.0
        s_dif = 0.0
        sj_difs: list[NDArray[np.complex128]] = []
        for pol_c in pols:
            sj_v = np.zeros(2 * li + 1, dtype=np.complex128)
            for mi in range(-li, li + 1):
                acc_a = 0.0 + 0.0j
                acc_b = 0.0 + 0.0j
                for lf in range(lf1, lf2 + 1, istep_lf):
                    for mf in range(-lf, lf + 1):
                        if abs(mf - mi) > 1:
                            continue
                        c_val = complex(np.dot(mlfli[(mi, mf, lf)], pol_c))
                        c_idx = col_pos[lf * (lf + 1) + mf]
                        acc_a += al[c_idx] * c_val
                        acc_b += bl[c_idx] * c_val
                sj_v[mi + li] = acc_b
                s_dir += float((acc_a * np.conj(acc_a)).real)
                s_dif += float((acc_b * np.conj(acc_b)).real)
            sj_difs.append(sj_v)
        direct_sig[p_idx] = s_dir * vkr * cfm
        cross_sig[p_idx] = s_dif * vkr * cfm
        angle_cache.append(
            (
                kdir,
                ylm,
                att_m,
                bl,
                np.array([vkr * cfm]),
                pols,
                sj_difs[0],
                d_att_dr.ravel(),
                d_att_dabs,
            )
        )

    # Loss and dL / d(cross_section)
    if loss_fn is not None:
        loss_val, dloss_di = loss_fn(cross_sig)
        loss_f = float(loss_val)
        dL_dI = np.ascontiguousarray(dloss_di, dtype=np.float64)
    else:
        assert target_cross_section is not None
        tgt = np.ascontiguousarray(target_cross_section, dtype=np.float64)
        diff = cross_sig - tgt
        loss_f = float(0.5 * np.sum(diff * diff))
        dL_dI = diff

    # Adjoint RHS g_tau = dL / d(tau*) and direct coordinate gradient dL / dR_a|_{a_j}
    g_tau = np.zeros((n_tot, n_rhs), dtype=np.complex128)
    grad_coords = np.zeros((nat, 3), dtype=np.float64)
    for p_idx in range(th.size):
        kdir, ylm, att_m, _bl, pref_arr, pols, _sj0, d_att_flat, d_att_dabs = angle_cache[p_idx]
        d_att_dr = d_att_flat.reshape(nat, 3)
        pref = float(pref_arr[0]) * float(dL_dI[p_idx])
        if abs(pref) == 0.0:
            continue
        # dL / d(bl*)
        dL_dbl = np.zeros(n_rhs, dtype=np.complex128)
        for pol_c in pols:
            for mi in range(-li, li + 1):
                sj = 0.0 + 0.0j
                for lf in range(lf1, lf2 + 1, istep_lf):
                    for mf in range(-lf, lf + 1):
                        if abs(mf - mi) > 1:
                            continue
                        c_idx = col_pos[lf * (lf + 1) + mf]
                        c_val = complex(np.dot(mlfli[(mi, mf, lf)], pol_c))
                        sj += _bl[c_idx] * c_val
                for lf in range(lf1, lf2 + 1, istep_lf):
                    for mf in range(-lf, lf + 1):
                        if abs(mf - mi) > 1:
                            continue
                        c_idx = col_pos[lf * (lf + 1) + mf]
                        c_val = complex(np.dot(mlfli[(mi, mf, lf)], pol_c))
                        dL_dbl[c_idx] += pref * sj * np.conj(c_val)

        # Accumulate into g_tau = sum_p conj(y_det)^T dL_dbl and direct grad_coords
        for j in range(nat):
            oj0, oj1 = int(offsets[j]), int(offsets[j + 1])
            yj = ylm[: oj1 - oj0]
            g_tau[oj0:oj1, :] += np.conj(att_m[j] * yj)[:, None] * dL_dbl[None, :]
            # dL / d(att_m[j]) = sum_c (yj @ tau_jc) * conj(dL_dbl_c)
            dL_datt_j = complex(np.dot(yj @ tau[oj0:oj1, :], np.conj(dL_dbl)))
            grad_coords[j] += 2.0 * np.real(dL_datt_j * d_att_dr[j])
        # Absorber contribution from all j != abs_idx
        for j in range(nat):
            if j == abs_idx:
                continue
            oj0, oj1 = int(offsets[j]), int(offsets[j + 1])
            yj = ylm[: oj1 - oj0]
            dL_datt_j = complex(np.dot(yj @ tau[oj0:oj1, :], np.conj(dL_dbl)))
            r_vec = coords[j] - coords[abs_idx]
            r_d = float(np.linalg.norm(r_vec))
            if r_d <= 1e-12:
                continue
            cs_th = float(np.dot(r_vec, kdir)) / r_d
            dr_att = -1j * k_eff * kdir * att_m[j]
            if idwsph == 0 and float(uj2[j]) != 0.0:
                grad_cs = (kdir - cs_th * (r_vec / r_d)) / r_d
                dr_att += att_m[j] * (k2_abs * float(uj2[j])) * grad_cs
            grad_coords[abs_idx] += 2.0 * np.real(dL_datt_j * (-dr_att))

    # Single adjoint back-substitution using the SAME LU factorization
    lam = lu_solve(lu_piv, g_tau, trans=2)  # (I - TG)^H lam = g_tau

    # Propagator gradient: dL/dR = 2 Re Tr[lam^H T (dG/dR) tau]
    for j in range(nat - 1):
        lj_max = int(tmatrix.lmax_type[int(atypes[j]) - 1])
        oj0, oj1 = int(offsets[j]), int(offsets[j + 1])
        swap_row = np.array(
            [lj * (lj + 1) - mj for lj in range(lj_max + 1) for mj in range(-lj, lj + 1)],
            dtype=np.int64,
        )
        swap_sgn_j = np.array(
            [
                -1.0 if ((lj + mj) & 1) else 1.0
                for lj in range(lj_max + 1)
                for mj in range(-lj, lj + 1)
            ],
            dtype=np.float64,
        )
        for k in range(j + 1, nat):
            lk_max = int(tmatrix.lmax_type[int(atypes[k]) - 1])
            ok0, ok1 = int(offsets[k]), int(offsets[k + 1])
            swap_col = np.array(
                [lk * (lk + 1) - mk for lk in range(lk_max + 1) for mk in range(-lk, lk + 1)],
                dtype=np.int64,
            )
            swap_sgn_k = np.array(
                [
                    -1.0 if ((lk + mk) & 1) else 1.0
                    for lk in range(lk_max + 1)
                    for mk in range(-lk, lk + 1)
                ],
                dtype=np.float64,
            )
            sgn_mat = swap_sgn_j[:, None] * swap_sgn_k[None, :]
            dg_kj = pair_dg[(j, k)]
            tl_lam_k = np.conj(t_diag[ok0:ok1, None]) * lam[ok0:ok1, :]
            tl_lam_j = np.conj(t_diag[oj0:oj1, None]) * lam[oj0:oj1, :]
            tau_j = tau[oj0:oj1, :]
            tau_k = tau[ok0:ok1, :]
            for c in range(3):
                # +dg_kj for dR_k, -dg_kj for dR_j
                dg_c = dg_kj[c]
                val_kj = complex(np.vdot(tl_lam_k, dg_c @ tau_j))
                dg_jk_c = (dg_c.T)[np.ix_(swap_row, swap_col)] * sgn_mat
                val_jk = complex(np.vdot(tl_lam_j, dg_jk_c @ tau_k))
                contrib = 2.0 * float((val_kj + val_jk).real)
                grad_coords[k, c] += contrib
                grad_coords[j, c] -= contrib

    return AdjointPEDResult(
        loss=loss_f,
        grad_coords=grad_coords,
        direct_signal=direct_sig,
        cross_section=cross_sig,
    )
