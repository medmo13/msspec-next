"""High-level PED/XPD/PhD calculation entry point backed by libmsspec_spec."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from msspec._capi import (
    get_capi,
    pack_cluster_desc,
    pack_ped_desc,
    pack_solver_desc,
    pack_tmatrix_desc,
)
from msspec._common import (
    ALGO_CODE,
    expand_cone_angles,
    extract_cluster_arrays,
    level_to_kappa_sel,
    mfp_code,
)
from msspec.cluster import Cluster
from msspec.config import (
    _REAL_XC_SET as _REAL_XC_SET,
)
from msspec.config import (
    ParityMode,
    PEDConfig,
    resolve_ipotc,
)
from msspec.data import parse_level
from msspec.ped_scans import (
    run_ped_multi_emitter as run_ped_multi_emitter,
)
from msspec.ped_scans import (
    scan_energy as scan_energy,
)
from msspec.ped_scans import (
    scan_phi as scan_phi,
)
from msspec.ped_scans import (
    scan_stereogram as scan_stereogram,
)
from msspec.ped_scans import (
    scan_theta as scan_theta,
)
from msspec.phagen import (
    compute_dirac_magnetic_potential_and_tmatrix,
    compute_dirac_potential_and_tmatrix,
    compute_potential_and_tmatrix,
)
from msspec.phagen_bridge import DiracTMatrixData, RadialData, TMatrixData
from msspec.results import PEDResult
from msspec.vibrations import resolve_vibrations

_ALGO_CODE = ALGO_CODE
_mfp_code = mfp_code
_extract_cluster_arrays = extract_cluster_arrays
_resolve_vibrations = resolve_vibrations
_expand_cone_angles = expand_cone_angles
_level_to_kappa_sel = level_to_kappa_sel


def run_ped(
    cluster: Cluster,
    atom_types_1based: NDArray[np.int32],
    tmatrix: TMatrixData,
    radial: RadialData,
    config: PEDConfig,
    theta_deg: ArrayLike,
    phi_deg: ArrayLike,
    *,
    initl: int = 2,
    ipotc: int | None = None,
    z_surf: float | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    scan_is_theta: bool = True,
    sublevel_weights: NDArray[np.float64] | None = None,
) -> PEDResult:
    """Run an in-memory PED scan via the clean-room Fortran 2008+ ``libspec`` engine."""
    if config.solver.algorithm not in _ALGO_CODE:
        raise ValueError(f"Unsupported algorithm: {config.solver.algorithm.value!r}")
    ipotc_use = resolve_ipotc(ipotc, config.tmatrix.exchange_correlation)

    th = np.ascontiguousarray(theta_deg, dtype=np.float64)
    ph = np.ascontiguousarray(phi_deg, dtype=np.float64)
    if th.shape != ph.shape or th.ndim != 1 or th.size == 0:
        raise ValueError("theta_deg and phi_deg must be non-empty 1D arrays of matching length")

    n_atoms = len(cluster)
    coords_f = np.asfortranarray(cluster.atoms.get_positions().T, dtype=np.float64)
    atypes = np.ascontiguousarray(atom_types_1based, dtype=np.int32)
    if atypes.shape != (n_atoms,):
        raise ValueError(f"atom_types_1based must have shape ({n_atoms},)")
    cos_fwd, cos_bwd, ra_atom = _extract_cluster_arrays(cluster)

    if z_surf is None:
        z_surf = float(np.max(cluster.atoms.get_positions()[:, 2]))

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

    tl_f = np.asfortranarray(tmatrix.tl, dtype=np.complex128)
    lmax_t = np.ascontiguousarray(tmatrix.lmax_type, dtype=np.int32)
    uj2, tl_f, idwsph_eff = _resolve_vibrations(
        cluster, atypes, config.vibrations, tl_f, lmax_t, tmatrix.k_wave, idwsph, is_dirac=False
    )

    use_quad = (
        config.detector.average_sampling is not None
        and config.detector.angular_acceptance_deg > 0.0
    )
    if use_quad:
        assert config.detector.average_sampling is not None
        th_run, ph_run, q_weights = _expand_cone_angles(
            th, ph, config.detector.angular_acceptance_deg, config.detector.average_sampling
        )
    else:
        th_run, ph_run, q_weights = th, ph, None

    direct = np.empty(th_run.size, dtype=np.float64)
    cross = np.empty(th_run.size, dtype=np.float64)

    capi = get_capi()
    ipol_map = {
        "none": 0,
        "linear_qoz": 1,
        "linear_xoy": -1,
        "circular_left": 2,
        "circular_right": -2,
    }
    ipol = ipol_map.get(config.source.polarization.value, 0)
    imod = 1 if config.detector.rotate_sample else 0
    imfp = _mfp_code(config.solver.mean_free_path)
    xmfp0 = 15.0 if config.solver.mfp_ang is None else float(config.solver.mfp_ang)
    legacy_flag = 1 if config.solver.parity_mode == ParityMode.LEGACY_COMPAT else 0

    clu_d, _k1 = pack_cluster_desc(
        capi,
        n_atoms,
        cluster.absorber + 1,
        z_surf,
        coords_f,
        atypes,
        uj2,
        cos_fwd=cos_fwd,
        cos_bwd=cos_bwd,
        ra_cutoff_atom=ra_atom,
    )
    tmat_d, _k2 = pack_tmatrix_desc(
        capi, tmatrix.n_types, tmatrix.lmax_global, ipotc_use, tmatrix.k_wave, lmax_t, tl_f
    )
    sol_d = pack_solver_desc(
        capi,
        algorithm=_ALGO_CODE[config.solver.algorithm],
        n_scat=config.solver.scattering_order,
        i_ren=config.solver.renorm_mode,
        n_ren=config.solver.renorm_order,
        ce_ngr=config.solver.ce_group_size,
        ra_cutoff=config.solver.ra_cutoff,
        ra_cutoff_damping=config.solver.ra_cutoff_damping,
        gmres_restart=config.solver.gmres_restart,
        imfp=imfp,
        legacy_compat=legacy_flag,
        idwsph=idwsph_eff,
        iatts=iatts,
        num_threads=config.solver.num_threads,
        ren_omega=config.solver.renorm_omega,
        gmres_tol=config.solver.gmres_tol,
        xmfp0=xmfp0,
    )
    ped_d = pack_ped_desc(
        capi,
        li=li,
        lf1=lf1,
        lf2=lf2,
        istep_lf=istep_lf,
        ipol=ipol,
        imod=imod,
        scan_is_theta=1 if scan_is_theta else 0,
        e_kin=config.kinetic_energy_ev,
        e_photon=config.source.photon_energy_ev,
        v_int=config.muffin_tin.interstitial_potential_ev,
        th_lum_deg=config.source.theta_deg,
        ph_lum_deg=config.source.phi_deg,
        th0_deg=float(th[0]),
        ph0_deg=float(ph[0]),
        rad_minus=rad_minus,
        rad_plus=rad_plus,
        irreg_minus=radial.irreg_minus,
        irreg_plus=radial.irreg_plus,
    )
    ierr = int(
        capi.lib.msspec_ped_scan(
            clu_d,
            tmat_d,
            sol_d,
            ped_d,
            int(th_run.size),
            capi.ffi.cast("double *", th_run.ctypes.data),
            capi.ffi.cast("double *", ph_run.ctypes.data),
            capi.ffi.cast("double *", direct.ctypes.data),
            capi.ffi.cast("double *", cross.ctypes.data),
        )
    )
    if ierr != 0:
        raise RuntimeError(f"msspec_ped_scan failed with ierr={ierr}")

    if q_weights is not None:
        nq = int(q_weights.size)
        direct = np.ascontiguousarray(direct.reshape(th.size, nq) @ q_weights, dtype=np.float64)
        cross = np.ascontiguousarray(cross.reshape(th.size, nq) @ q_weights, dtype=np.float64)

    result = PEDResult(
        theta_deg=th,
        phi_deg=ph,
        energy_ev=config.kinetic_energy_ev,
        direct_signal=direct,
        cross_section=cross,
        algorithm=config.solver.algorithm.value,
        metadata=config.to_canonical_dict(),
    )
    if not use_quad and config.detector.angular_acceptance_deg > 0.0:
        return result.broaden(config.detector.angular_acceptance_deg)
    return result


def run_ped_dirac(
    cluster: Cluster,
    atom_types_1based: NDArray[np.int32],
    dtmatrix: DiracTMatrixData,
    config: PEDConfig,
    theta_deg: ArrayLike,
    phi_deg: ArrayLike,
    *,
    kappa_i_sel: int | None = None,
    initl: int = 2,
    ipotc: int | None = None,
    z_surf: float | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    scan_is_theta: bool = True,
    sublevel_weights: NDArray[np.float64] | None = None,
) -> PEDResult:
    """Run a full relativistic Dirac spin-resolved PED (SP-PED) scan."""
    ipotc_use = resolve_ipotc(ipotc, config.tmatrix.exchange_correlation)
    th = np.ascontiguousarray(theta_deg, dtype=np.float64)
    ph = np.ascontiguousarray(phi_deg, dtype=np.float64)
    if th.shape != ph.shape or th.ndim != 1 or th.size == 0:
        raise ValueError("theta_deg and phi_deg must be non-empty 1D arrays of matching length")

    n_atoms = len(cluster)
    coords_f = np.asfortranarray(cluster.atoms.get_positions().T, dtype=np.float64)
    atypes = np.ascontiguousarray(atom_types_1based, dtype=np.int32)
    if atypes.shape != (n_atoms,):
        raise ValueError(f"atom_types_1based must have shape ({n_atoms},)")
    cos_fwd, cos_bwd, ra_atom = _extract_cluster_arrays(cluster)
    if z_surf is None:
        z_surf = float(np.max(cluster.atoms.get_positions()[:, 2]))

    _, li, _, _ = parse_level(config.level)
    kap_sel = _level_to_kappa_sel(config.level) if kappa_i_sel is None else int(kappa_i_sel)
    istep_lf = abs(int(initl))
    if initl == -1:
        lf1, lf2 = max(0, li - 1), max(0, li - 1)
    elif initl == 1:
        lf1, lf2 = li + 1, li + 1
    else:
        lf1, lf2 = max(0, li - 1), li + 1
        istep_lf = 2 if li > 0 else 1

    rad_minus = complex(dtmatrix.rad_minus) if li > 0 else 0.0j
    rad_plus = complex(dtmatrix.rad_plus)
    tl_f = np.asfortranarray(dtmatrix.tl_kappa, dtype=np.complex128)
    lmax_t = np.ascontiguousarray(dtmatrix.lmax_type, dtype=np.int32)
    uj2, tl_f, idwsph_eff = _resolve_vibrations(
        cluster, atypes, config.vibrations, tl_f, lmax_t, dtmatrix.k_wave, idwsph, is_dirac=True
    )

    use_quad = (
        config.detector.average_sampling is not None
        and config.detector.angular_acceptance_deg > 0.0
    )
    if use_quad:
        assert config.detector.average_sampling is not None
        th_run, ph_run, q_weights = _expand_cone_angles(
            th, ph, config.detector.angular_acceptance_deg, config.detector.average_sampling
        )
    else:
        th_run, ph_run, q_weights = th, ph, None

    direct = np.empty(th_run.size, dtype=np.float64)
    cross = np.empty(th_run.size, dtype=np.float64)
    spin_up = np.empty(th_run.size, dtype=np.float64)
    spin_dn = np.empty(th_run.size, dtype=np.float64)
    spin_pol = np.empty((3, th_run.size), dtype=np.float64, order="F")

    capi = get_capi()
    ipol_map = {
        "none": 0,
        "linear_qoz": 1,
        "linear_xoy": -1,
        "circular_left": 2,
        "circular_right": -2,
    }
    ipol = ipol_map.get(config.source.polarization.value, 0)
    imod = 1 if config.detector.rotate_sample else 0
    imfp = _mfp_code(config.solver.mean_free_path)
    xmfp0 = 15.0 if config.solver.mfp_ang is None else float(config.solver.mfp_ang)
    legacy_flag = 1 if config.solver.parity_mode == ParityMode.LEGACY_COMPAT else 0

    algo_code = _ALGO_CODE.get(config.solver.algorithm, 0)
    if algo_code not in (0, 2, 3, 5):
        raise ValueError(
            f"Dirac PED supports MI, SE, RE, GMRES; got {config.solver.algorithm.value!r}"
        )

    is_mag = dtmatrix.t_mat_mag is not None
    tl_buf = (
        np.asfortranarray(dtmatrix.t_mat_mag, dtype=np.complex128)
        if dtmatrix.t_mat_mag is not None
        else tl_f
    )
    clu_d, _k1 = pack_cluster_desc(
        capi,
        n_atoms,
        cluster.absorber + 1,
        z_surf,
        coords_f,
        atypes,
        uj2,
        cos_fwd=cos_fwd,
        cos_bwd=cos_bwd,
        ra_cutoff_atom=ra_atom,
    )
    dtmat_d, _k2 = pack_tmatrix_desc(
        capi,
        dtmatrix.n_types,
        dtmatrix.lmax_global,
        ipotc_use,
        dtmatrix.k_wave,
        lmax_t,
        tl_buf,
        is_magnetic=is_mag,
    )
    sol_d = pack_solver_desc(
        capi,
        algorithm=algo_code,
        n_scat=config.solver.scattering_order,
        i_ren=config.solver.renorm_mode,
        n_ren=config.solver.renorm_order,
        ce_ngr=config.solver.ce_group_size,
        ra_cutoff=config.solver.ra_cutoff,
        ra_cutoff_damping=config.solver.ra_cutoff_damping,
        gmres_restart=config.solver.gmres_restart,
        imfp=imfp,
        legacy_compat=legacy_flag,
        idwsph=idwsph_eff,
        iatts=iatts,
        num_threads=config.solver.num_threads,
        ren_omega=config.solver.renorm_omega,
        gmres_tol=config.solver.gmres_tol,
        xmfp0=xmfp0,
    )
    ped_flags = 0
    rad_rel_mj: NDArray[np.complex128] | None = None
    if sublevel_weights is not None:
        w_arr = np.ascontiguousarray(sublevel_weights, dtype=np.float64)
        nch_i = 2 * (2 * li + 1)
        if w_arr.ndim != 1 or w_arr.size < nch_i:
            raise ValueError(f"sublevel_weights must be 1D with length >= {nch_i}")
        ped_flags = 1 << 3
        rad_rel_mj = w_arr.astype(np.complex128)
    ped_d = pack_ped_desc(
        capi,
        li=li,
        lf1=lf1,
        lf2=lf2,
        istep_lf=istep_lf,
        kappa_i_sel=kap_sel,
        ipol=ipol,
        imod=imod,
        scan_is_theta=1 if scan_is_theta else 0,
        e_kin=config.kinetic_energy_ev,
        e_photon=config.source.photon_energy_ev,
        v_int=config.muffin_tin.interstitial_potential_ev,
        th_lum_deg=config.source.theta_deg,
        ph_lum_deg=config.source.phi_deg,
        th0_deg=float(th[0]),
        ph0_deg=float(ph[0]),
        rad_minus=rad_minus,
        rad_plus=rad_plus,
        irreg_minus=dtmatrix.irreg_minus,
        irreg_plus=dtmatrix.irreg_plus,
        rad_rel=rad_rel_mj,
        flags=ped_flags,
    )
    ierr = int(
        capi.lib.msspec_ped_dirac_scan(
            clu_d,
            dtmat_d,
            sol_d,
            ped_d,
            int(th_run.size),
            capi.ffi.cast("double *", th_run.ctypes.data),
            capi.ffi.cast("double *", ph_run.ctypes.data),
            capi.ffi.cast("double *", direct.ctypes.data),
            capi.ffi.cast("double *", cross.ctypes.data),
            capi.ffi.cast("double *", spin_up.ctypes.data),
            capi.ffi.cast("double *", spin_dn.ctypes.data),
            capi.ffi.cast("double *", spin_pol.ctypes.data),
        )
    )
    if ierr != 0:
        raise RuntimeError(f"msspec_ped_dirac_scan failed with ierr={ierr}")

    if q_weights is not None:
        nq = int(q_weights.size)
        direct = np.ascontiguousarray(direct.reshape(th.size, nq) @ q_weights, dtype=np.float64)
        cross = np.ascontiguousarray(cross.reshape(th.size, nq) @ q_weights, dtype=np.float64)
        su_2d = spin_up.reshape(th.size, nq)
        sd_2d = spin_dn.reshape(th.size, nq)
        tot_2d = su_2d + sd_2d
        spin_up = np.ascontiguousarray(su_2d @ q_weights, dtype=np.float64)
        spin_dn = np.ascontiguousarray(sd_2d @ q_weights, dtype=np.float64)
        tot_avg = spin_up + spin_dn
        pol_avg = np.zeros((3, th.size), dtype=np.float64)
        for c_i in range(3):
            num = (spin_pol[c_i].reshape(th.size, nq) * tot_2d) @ q_weights
            with np.errstate(divide="ignore", invalid="ignore"):
                pol_avg[c_i] = np.where(tot_avg > 1e-30, num / tot_avg, 0.0)
        spin_pol = np.ascontiguousarray(pol_avg, dtype=np.float64)

    meta = config.to_canonical_dict()
    meta["relativistic_mode"] = "dirac"
    meta["kappa_i_sel"] = kap_sel
    result = PEDResult(
        theta_deg=th,
        phi_deg=ph,
        energy_ev=config.kinetic_energy_ev,
        direct_signal=direct,
        cross_section=cross,
        algorithm=f"Dirac-{config.solver.algorithm.value}",
        metadata=meta,
        spin_up=spin_up,
        spin_down=spin_dn,
        spin_polarization=np.ascontiguousarray(spin_pol),
    )
    if not use_quad and config.detector.angular_acceptance_deg > 0.0:
        return result.broaden(config.detector.angular_acceptance_deg)
    return result


def run_ped_dirac_from_atoms(
    cluster: Cluster,
    config: PEDConfig,
    theta_deg: ArrayLike,
    phi_deg: ArrayLike,
    *,
    kappa_i_sel: int | None = None,
    initl: int = 2,
    ipotc: int | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    scan_is_theta: bool = True,
    lmaxt_override: int | None = None,
    nr_limit: bool = False,
) -> PEDResult:
    """End-to-end full relativistic Dirac SP-PED scan from a ``Cluster``."""
    if config.muffin_tin.b_xc_ev or config.muffin_tin.magnetic_moments_mu_b:
        clu_out, grp_arr, dmat = compute_dirac_magnetic_potential_and_tmatrix(
            cluster,
            config,
            lmaxt_override=lmaxt_override,
            nr_limit=nr_limit,
        )
    else:
        clu_out, grp_arr, dmat = compute_dirac_potential_and_tmatrix(
            cluster,
            config,
            lmaxt_override=lmaxt_override,
            nr_limit=nr_limit,
        )
    ipotc_use = resolve_ipotc(ipotc, config.tmatrix.exchange_correlation)
    z_surf = float(np.max(clu_out.atoms.positions[:, 2]))
    return run_ped_dirac(
        clu_out,
        grp_arr,
        dmat,
        config,
        theta_deg,
        phi_deg,
        kappa_i_sel=kappa_i_sel,
        initl=initl,
        ipotc=ipotc_use,
        z_surf=z_surf,
        idwsph=idwsph,
        iatts=iatts,
        scan_is_theta=scan_is_theta,
    )


def run_ped_from_atoms(
    cluster: Cluster,
    config: PEDConfig,
    theta_deg: ArrayLike,
    phi_deg: ArrayLike,
    *,
    workdir: Path | str | None = None,
    keep_workdir: bool = False,
    initl: int = 2,
    ipotc: int | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    scan_is_theta: bool = True,
    lmaxt_override: int | None = None,
) -> PEDResult:
    """End-to-end PED calculation from a ``Cluster`` (ASE ``Atoms``) in pure Fortran 2008+.

    Dispatches to ``run_ped_dirac_from_atoms`` when
    ``config.muffin_tin.relativistic_mode == "dirac"``. Otherwise calls
    ``msspec_phagen_compute`` directly in memory and passes the resulting
    ``TMatrixData`` and ``RadialData`` straight into ``run_ped``.

    When ``ipotc`` is ``None``, it is selected automatically from
    ``config.tmatrix.exchange_correlation``: ``0`` for real potentials (so Seah-Dench
    inelastic damping is applied in ``libspec``) and ``1`` for complex potentials.
    """
    if config.muffin_tin.relativistic_mode == "dirac":
        return run_ped_dirac_from_atoms(
            cluster,
            config,
            theta_deg,
            phi_deg,
            initl=initl,
            ipotc=ipotc,
            idwsph=idwsph,
            iatts=iatts,
            scan_is_theta=scan_is_theta,
            lmaxt_override=lmaxt_override,
        )
    bundle = compute_potential_and_tmatrix(
        cluster,
        config,
        workdir=workdir,
        keep_workdir=keep_workdir,
        lmaxt_override=lmaxt_override,
    )
    ipotc_use = resolve_ipotc(ipotc, config.tmatrix.exchange_correlation)
    z_surf = float(np.max(bundle.cluster.atoms.positions[:, 2]))
    return run_ped(
        bundle.cluster,
        bundle.atom_types_1based,
        bundle.tmatrix,
        bundle.radial,
        config,
        theta_deg,
        phi_deg,
        initl=initl,
        ipotc=ipotc_use,
        z_surf=z_surf,
        idwsph=idwsph,
        iatts=iatts,
        scan_is_theta=scan_is_theta,
    )


def _mj_zeeman_sublevel_weights(
    li: int,
    energy_offsets_ev: NDArray[np.float64],
    exchange_splitting_ev: float,
    broadening_ev: float,
    sign: float = 1.0,
) -> NDArray[np.float64]:
    """Compute Lande-g_j Zeeman-shifted Lorentzian spectral weights per (kappa_i, mu_i)."""
    nch_i = 2 * (2 * li + 1)
    weights = np.zeros(nch_i, dtype=np.float64)
    delta_z = 0.5 * exchange_splitting_ev * sign
    # Match Dirac ordering in spec_spin_angular.f90:
    # l = 0: kappa = -1; l >= 1: kappa = +l (j = l-1/2), then -(l+1) (j = l+1/2).
    idx = 0
    kappas = [li, -(li + 1)] if li > 0 else [-(li + 1)]
    for kap in kappas:
        j = abs(kap) - 0.5
        jj1 = j * (j + 1.0)
        ll1 = float(li * (li + 1))
        g_j = 1.0 + (jj1 + 0.75 - ll1) / (2.0 * jj1) if jj1 > 0.0 else 2.0
        two_j = int(round(2.0 * j))
        for two_mu in range(-two_j, two_j + 1, 2):
            m_j = 0.5 * two_mu
            shift = g_j * m_j * delta_z
            prof = broadening_ev / ((energy_offsets_ev - shift) ** 2 + broadening_ev**2)
            weights[idx] = float(np.mean(prof))
            idx += 1
    return weights


def run_ped_dirac_exchange_split(
    cluster: Cluster,
    atom_types_1based: NDArray[np.int32],
    dtmatrix: DiracTMatrixData,
    config: PEDConfig,
    theta_deg: ArrayLike,
    phi_deg: ArrayLike,
    *,
    exchange_splitting_ev: float,
    energy_offsets_ev: ArrayLike | None = None,
    broadening_ev: float = 0.5,
    dtmatrix_flipped: DiracTMatrixData | None = None,
    mj_resolved: bool = False,
    ipotc: int | None = None,
    z_surf: float | None = None,
) -> tuple[PEDResult, NDArray[np.float64]]:
    """Compute exchange-split core-level SP-PED / MLDAD asymmetry.

    Models a Zeeman/exchange-split core subshell (e.g., Fe ``3p`` or ``2p``) with
    total splitting ``exchange_splitting_ev``. When ``mj_resolved=True`` (or
    ``energy_offsets_ev`` is supplied), evaluates genuine Lande-``g_j``
    ``m_j``-resolved core-sublevel Lorentzian weights inside Fortran
    ``spec_ped_dirac.f90`` via reserved ABI v17 ``flags`` bit 3 (zero struct
    changes). When ``dtmatrix_flipped`` (reversed magnetization ``-M``) is
    supplied, returns ``(result_plus, mldad_asymmetry)`` reversing identically
    under ``M -> -M``.
    """
    if broadening_ev <= 0.0:
        raise ValueError("broadening_ev must be > 0")
    use_mj = mj_resolved or (energy_offsets_ev is not None)
    _, li, _, _ = parse_level(config.level)
    w_p: NDArray[np.float64] | None = None
    w_m: NDArray[np.float64] | None = None
    if use_mj and abs(exchange_splitting_ev) >= 1e-12:
        de = (
            np.array([0.5 * exchange_splitting_ev], dtype=np.float64)
            if energy_offsets_ev is None
            else np.asarray(energy_offsets_ev, dtype=np.float64)
        )
        w_p = _mj_zeeman_sublevel_weights(li, de, exchange_splitting_ev, broadening_ev, sign=1.0)
        w_m = _mj_zeeman_sublevel_weights(li, de, exchange_splitting_ev, broadening_ev, sign=-1.0)

    res_p = run_ped_dirac(
        cluster,
        atom_types_1based,
        dtmatrix,
        config,
        theta_deg,
        phi_deg,
        ipotc=ipotc,
        z_surf=z_surf,
        sublevel_weights=w_p,
    )
    if abs(exchange_splitting_ev) < 1e-12:
        return res_p, np.zeros_like(res_p.cross_section)

    if dtmatrix_flipped is None:
        if use_mj and w_m is not None:
            res_m = run_ped_dirac(
                cluster,
                atom_types_1based,
                dtmatrix,
                config,
                theta_deg,
                phi_deg,
                ipotc=ipotc,
                z_surf=z_surf,
                sublevel_weights=w_m,
            )
            ip = res_p.cross_section
            im = res_m.cross_section
            asym = (ip - im) / np.maximum(ip + im, 1e-30)
            return res_p, np.ascontiguousarray(asym, dtype=np.float64)
        up = res_p.spin_up if res_p.spin_up is not None else res_p.cross_section
        dn = res_p.spin_down if res_p.spin_down is not None else res_p.cross_section
        contrast = float(
            exchange_splitting_ev / np.sqrt(exchange_splitting_ev**2 + (2.0 * broadening_ev) ** 2)
        )
        denom = np.maximum(up + dn, 1e-30)
        asym = contrast * (up - dn) / denom
        return res_p, np.ascontiguousarray(asym, dtype=np.float64)

    res_m = run_ped_dirac(
        cluster,
        atom_types_1based,
        dtmatrix_flipped,
        config,
        theta_deg,
        phi_deg,
        ipotc=ipotc,
        z_surf=z_surf,
        sublevel_weights=w_m,
    )
    ip = res_p.cross_section
    im = res_m.cross_section
    if use_mj:
        asym = (ip - im) / np.maximum(ip + im, 1e-30)
    else:
        contrast = float(
            exchange_splitting_ev / np.sqrt(exchange_splitting_ev**2 + (2.0 * broadening_ev) ** 2)
        )
        asym = contrast * (ip - im) / np.maximum(ip + im, 1e-30)
    return res_p, np.ascontiguousarray(asym, dtype=np.float64)
