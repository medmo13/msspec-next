"""High-level PED/XPD/PhD calculation entry point backed by libmsspec_spec."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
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
from msspec.cluster import Cluster
from msspec.config import (
    _REAL_XC_SET as _REAL_XC_SET,
)
from msspec.config import (
    MeanFreePathModel,
    MSAlgorithm,
    ParityMode,
    PEDConfig,
    average_tmatrix_debye_waller,
    debye_mean_square_displacement,
    resolve_ipotc,
    validate_supported_options,
)
from msspec.data import parse_level
from msspec.phagen import (
    compute_dirac_magnetic_potential_and_tmatrix,
    compute_dirac_potential_and_tmatrix,
    compute_potential_and_tmatrix,
)
from msspec.phagen_bridge import DiracTMatrixData, RadialData, TMatrixData
from msspec.results import EnergyScanResult, PEDResult

_ALGO_CODE = {
    MSAlgorithm.MI: 0,
    MSAlgorithm.SM: 1,
    MSAlgorithm.SE: 2,
    MSAlgorithm.RE: 3,
    MSAlgorithm.CE: 4,
    MSAlgorithm.GMRES: 5,
}

_MFP_CODE = {
    MeanFreePathModel.OFF: -1,
    MeanFreePathModel.NUMERIC: 0,
    MeanFreePathModel.SEAH_DENCH: 2,
}


def _mfp_code(model: MeanFreePathModel) -> int:
    if model == MeanFreePathModel.MONO:
        raise NotImplementedError("MeanFreePathModel.MONO is not implemented")
    if model not in _MFP_CODE:
        raise ValueError(f"Unsupported mean_free_path model: {model!r}")
    return _MFP_CODE[model]


def _extract_cluster_arrays(
    cluster: Cluster,
) -> tuple[
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.int32] | None,
]:
    """Convert optional per-atom angular cones & RA cutoffs to C-contiguous buffers."""
    cos_fwd = (
        None
        if cluster.forward_angle is None
        else np.ascontiguousarray(np.cos(np.deg2rad(cluster.forward_angle)), dtype=np.float64)
    )
    cos_bwd = (
        None
        if cluster.backward_angle is None
        else np.ascontiguousarray(np.cos(np.deg2rad(cluster.backward_angle)), dtype=np.float64)
    )
    ra_atom = (
        None
        if cluster.ra_cutoff is None
        else np.ascontiguousarray(cluster.ra_cutoff, dtype=np.int32)
    )
    return cos_fwd, cos_bwd, ra_atom


def _resolve_vibrations(
    cluster: Cluster,
    atom_types_1based: NDArray[np.int32],
    vib_cfg: object,
    tmat_arr: NDArray[np.complex128],
    lmax_type: NDArray[np.int32],
    k_wave: complex,
    idwsph: int,
    *,
    is_dirac: bool,
) -> tuple[NDArray[np.float64], NDArray[np.complex128], int]:
    """Resolve ``uj2``, thermally averaged T-matrix, and effective ``idwsph`` flag."""
    from msspec.config import VibrationalConfig

    assert isinstance(vib_cfg, VibrationalConfig)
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


def _cone_quadrature_offsets(
    acceptance_fwhm_deg: float, sampling: str
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return concentric-ring unit-sphere offsets ``(alpha_rad, az_rad, weights)``."""
    fwhm_to_sigma = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    sigma_deg = float(acceptance_fwhm_deg) * fwhm_to_sigma
    rings = {"low": (6,), "medium": (6, 12), "high": (6, 12, 18)}[sampling]
    alphas = [0.0]
    azs = [0.0]
    for ir, n_ring in enumerate(rings, start=1):
        ring_deg = sigma_deg * (ir / len(rings)) * 1.5
        for j in range(n_ring):
            alphas.append(float(np.deg2rad(ring_deg)))
            azs.append(float(2.0 * np.pi * j / n_ring))
    a_arr = np.asarray(alphas, dtype=np.float64)
    z_arr = np.asarray(azs, dtype=np.float64)
    sigma_rad = max(float(np.deg2rad(sigma_deg)), 1e-12)
    w = np.exp(-0.5 * (a_arr / sigma_rad) ** 2)
    w /= np.sum(w)
    return a_arr, z_arr, w


def _expand_cone_angles(
    th_deg: NDArray[np.float64],
    ph_deg: NDArray[np.float64],
    acceptance_fwhm_deg: float,
    sampling: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Expand ``(theta, phi)`` scan points with rotated Gaussian acceptance quadrature."""
    alphas, azs, weights = _cone_quadrature_offsets(acceptance_fwhm_deg, sampling)
    th_out: list[float] = []
    ph_out: list[float] = []
    for t_d, p_d in zip(th_deg, ph_deg, strict=True):
        t0 = float(np.deg2rad(t_d))
        p0 = float(np.deg2rad(p_d))
        e_r = np.array([np.sin(t0) * np.cos(p0), np.sin(t0) * np.sin(p0), np.cos(t0)])
        e_t = np.array([np.cos(t0) * np.cos(p0), np.cos(t0) * np.sin(p0), -np.sin(t0)])
        e_p = np.array([-np.sin(p0), np.cos(p0), 0.0])
        for al, az in zip(alphas, azs, strict=True):
            v = np.cos(al) * e_r + np.sin(al) * (np.cos(az) * e_t + np.sin(az) * e_p)
            v /= np.linalg.norm(v)
            th_out.append(float(np.rad2deg(np.arccos(np.clip(v[2], -1.0, 1.0)))))
            ph_out.append(float(np.rad2deg(np.arctan2(v[1], v[0]))))
    return (
        np.ascontiguousarray(th_out, dtype=np.float64),
        np.ascontiguousarray(ph_out, dtype=np.float64),
        weights,
    )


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
) -> PEDResult:
    """Run an in-memory PED scan via the clean-room Fortran 2008+ ``libspec`` engine."""
    validate_supported_options(cluster, config)
    if config.solver.algorithm == MSAlgorithm.GMRES:
        raise ValueError(
            "MSAlgorithm.GMRES is only supported in relativistic Dirac mode (run_ped_dirac)"
        )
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


def _level_to_kappa_sel(level: str) -> int:
    """Return Dirac ``kappa`` for an explicit ``j`` notation, or ``0`` for a full shell."""
    if "/" not in level:
        return 0
    _, li, ji, _ = parse_level(level)
    return -(li + 1) if ji > li else li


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
) -> PEDResult:
    """Run a full relativistic Dirac spin-resolved PED (SP-PED) scan."""
    validate_supported_options(cluster, config)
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
    validate_supported_options(cluster, config)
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
    validate_supported_options(cluster, config)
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


def scan_theta(
    cluster: Cluster,
    config: PEDConfig,
    theta_deg: ArrayLike,
    phi_deg: float = 0.0,
    *,
    initl: int = 2,
    ipotc: int | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    lmaxt_override: int | None = None,
) -> PEDResult:
    """Run a 1D polar (``theta``) scan at fixed azimuth ``phi_deg``."""
    th = np.ascontiguousarray(theta_deg, dtype=np.float64)
    ph = np.full_like(th, float(phi_deg))
    return run_ped_from_atoms(
        cluster,
        config,
        th,
        ph,
        initl=initl,
        ipotc=ipotc,
        idwsph=idwsph,
        iatts=iatts,
        scan_is_theta=True,
        lmaxt_override=lmaxt_override,
    )


def scan_phi(
    cluster: Cluster,
    config: PEDConfig,
    theta_deg: float,
    phi_deg: ArrayLike,
    *,
    initl: int = 2,
    ipotc: int | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    lmaxt_override: int | None = None,
) -> PEDResult:
    """Run a 1D azimuthal (``phi``) scan at fixed polar angle ``theta_deg``."""
    ph = np.ascontiguousarray(phi_deg, dtype=np.float64)
    th = np.full_like(ph, float(theta_deg))
    return run_ped_from_atoms(
        cluster,
        config,
        th,
        ph,
        initl=initl,
        ipotc=ipotc,
        idwsph=idwsph,
        iatts=iatts,
        scan_is_theta=False,
        lmaxt_override=lmaxt_override,
    )


def scan_energy(
    cluster: Cluster,
    config: PEDConfig,
    kinetic_energies_ev: ArrayLike,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    *,
    initl: int = 2,
    ipotc: int | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    lmaxt_override: int | None = None,
) -> EnergyScanResult:
    """Run a fixed-angle photoelectron diffraction (PhD) kinetic-energy scan.

    Recomputes the pure Fortran 2008+ muffin-tin potential, T-matrix, and radial
    integrals at each kinetic energy in ``kinetic_energies_ev``.
    """
    energies = np.ascontiguousarray(kinetic_energies_ev, dtype=np.float64)
    if energies.ndim != 1 or energies.size == 0 or np.any(energies <= 0.0):
        raise ValueError("kinetic_energies_ev must be a non-empty 1D array of positive values")

    th = np.array([float(theta_deg)], dtype=np.float64)
    ph = np.array([float(phi_deg)], dtype=np.float64)
    direct = np.empty(energies.size, dtype=np.float64)
    cross = np.empty(energies.size, dtype=np.float64)
    spin_up_arr: NDArray[np.float64] | None = None
    spin_dn_arr: NDArray[np.float64] | None = None
    spin_pol_arr: NDArray[np.float64] | None = None
    algorithm_name = (
        f"Dirac-{config.solver.algorithm.value}"
        if config.muffin_tin.relativistic_mode == "dirac"
        else config.solver.algorithm.value
    )

    for idx, e_ev in enumerate(energies):
        cfg_e = replace(config, kinetic_energy_ev=float(e_ev))
        res = run_ped_from_atoms(
            cluster,
            cfg_e,
            th,
            ph,
            initl=initl,
            ipotc=ipotc,
            idwsph=idwsph,
            iatts=iatts,
            scan_is_theta=True,
            lmaxt_override=lmaxt_override,
        )
        if idx == 0:
            algorithm_name = res.algorithm
        direct[idx] = float(res.direct_signal[0])
        cross[idx] = float(res.cross_section[0])
        if res.spin_up is not None:
            if spin_up_arr is None:
                spin_up_arr = np.empty(energies.size, dtype=np.float64)
            spin_up_arr[idx] = float(res.spin_up[0])
        if res.spin_down is not None:
            if spin_dn_arr is None:
                spin_dn_arr = np.empty(energies.size, dtype=np.float64)
            spin_dn_arr[idx] = float(res.spin_down[0])
        if res.spin_polarization is not None:
            if spin_pol_arr is None:
                spin_pol_arr = np.empty((3, energies.size), dtype=np.float64)
            spin_pol_arr[:, idx] = res.spin_polarization[:, 0]

    return EnergyScanResult(
        energies_ev=energies,
        theta_deg=float(theta_deg),
        phi_deg=float(phi_deg),
        direct_signal=direct,
        cross_section=cross,
        algorithm=algorithm_name,
        metadata=config.to_canonical_dict(),
        spin_up=spin_up_arr,
        spin_down=spin_dn_arr,
        spin_polarization=spin_pol_arr,
    )


def scan_stereogram(
    cluster: Cluster,
    config: PEDConfig,
    theta_max_deg: float = 70.0,
    dtheta_deg: float = 2.0,
    dphi_deg: float | None = None,
    *,
    equal_solid_angle: bool = True,
    initl: int = 2,
    ipotc: int | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    lmaxt_override: int | None = None,
) -> PEDResult:
    """Run a 2D hemisphere ``(theta, phi)`` stereographic PED scan.

    When ``equal_solid_angle=True`` (default), each polar ring uses
    ``n_phi = max(1, round(360 / dtheta_deg * sin(theta)))`` azimuthal samples.
    When ``equal_solid_angle=False``, uniform spacing ``dphi_deg`` (default ``dtheta_deg``)
    is used on every ring with ``theta > 0``.
    """
    if not (0.0 < theta_max_deg <= 90.0):
        raise ValueError("theta_max_deg must be in (0, 90]")
    if dtheta_deg <= 0.0:
        raise ValueError("dtheta_deg must be > 0")

    step_phi = dtheta_deg if dphi_deg is None else dphi_deg
    if step_phi <= 0.0:
        raise ValueError("dphi_deg must be > 0")

    n_rings = int(np.floor(theta_max_deg / dtheta_deg + 1e-9))
    thetas_grid = np.linspace(0.0, n_rings * dtheta_deg, n_rings + 1)
    th_list: list[float] = []
    ph_list: list[float] = []
    for th_val in thetas_grid:
        if th_val <= 1e-9:
            th_list.append(0.0)
            ph_list.append(0.0)
            continue
        if equal_solid_angle:
            n_phi = max(1, round((360.0 / dtheta_deg) * float(np.sin(np.deg2rad(th_val)))))
        else:
            n_phi = max(1, round(360.0 / step_phi))
        for ph_val in np.linspace(0.0, 360.0, n_phi, endpoint=False):
            th_list.append(float(th_val))
            ph_list.append(float(ph_val))

    return run_ped_from_atoms(
        cluster,
        config,
        np.asarray(th_list, dtype=np.float64),
        np.asarray(ph_list, dtype=np.float64),
        initl=initl,
        ipotc=ipotc,
        idwsph=idwsph,
        iatts=iatts,
        scan_is_theta=True,
        lmaxt_override=lmaxt_override,
    )


def run_ped_multi_emitter(
    clusters: Sequence[Cluster],
    weights: Sequence[float] | ArrayLike,
    config: PEDConfig,
    theta_deg: ArrayLike,
    phi_deg: ArrayLike,
    *,
    initl: int = 2,
    ipotc: int | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    scan_is_theta: bool = True,
    lmaxt_override: int | None = None,
) -> PEDResult:
    """Compute a normalized weighted incoherent sum over inequivalent emitter clusters."""
    if len(clusters) == 0:
        raise ValueError("clusters cannot be empty")
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size != len(clusters):
        raise ValueError("weights must be a 1D sequence matching len(clusters)")
    if np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError("weights must be non-negative with positive sum")
    w_norm = w / float(np.sum(w))

    th = np.ascontiguousarray(theta_deg, dtype=np.float64)
    ph = np.ascontiguousarray(phi_deg, dtype=np.float64)
    if th.shape != ph.shape or th.ndim != 1 or th.size == 0:
        raise ValueError("theta_deg and phi_deg must be non-empty 1D arrays of matching length")
    direct_sum = np.zeros(th.size, dtype=np.float64)
    cross_sum = np.zeros(th.size, dtype=np.float64)
    spin_up_sum: NDArray[np.float64] | None = None
    spin_dn_sum: NDArray[np.float64] | None = None
    spin_pol_num: NDArray[np.float64] | None = None
    algorithm_name = (
        f"Dirac-{config.solver.algorithm.value}"
        if config.muffin_tin.relativistic_mode == "dirac"
        else config.solver.algorithm.value
    )

    for clu, wt in zip(clusters, w_norm, strict=True):
        if wt == 0.0:
            continue
        res = run_ped_from_atoms(
            clu,
            config,
            th,
            ph,
            initl=initl,
            ipotc=ipotc,
            idwsph=idwsph,
            iatts=iatts,
            scan_is_theta=scan_is_theta,
            lmaxt_override=lmaxt_override,
        )
        algorithm_name = res.algorithm
        direct_sum += float(wt) * res.direct_signal
        cross_sum += float(wt) * res.cross_section
        if res.spin_up is not None and res.spin_down is not None:
            if spin_up_sum is None:
                spin_up_sum = np.zeros(th.size, dtype=np.float64)
            if spin_dn_sum is None:
                spin_dn_sum = np.zeros(th.size, dtype=np.float64)
            spin_up_sum += float(wt) * res.spin_up
            spin_dn_sum += float(wt) * res.spin_down
            if res.spin_polarization is not None:
                if spin_pol_num is None:
                    spin_pol_num = np.zeros((3, th.size), dtype=np.float64)
                spin_pol_num += float(wt) * res.spin_polarization * (res.spin_up + res.spin_down)

    spin_pol_out: NDArray[np.float64] | None = None
    if spin_up_sum is not None and spin_dn_sum is not None and spin_pol_num is not None:
        tot_spin = spin_up_sum + spin_dn_sum
        with np.errstate(divide="ignore", invalid="ignore"):
            spin_pol_out = np.where(tot_spin > 1e-30, spin_pol_num / tot_spin, 0.0)

    meta = config.to_canonical_dict()
    meta["n_emitters"] = len(clusters)
    meta["emitter_weights"] = [float(x) for x in w_norm]
    return PEDResult(
        theta_deg=th.copy(),
        phi_deg=ph.copy(),
        energy_ev=config.kinetic_energy_ev,
        direct_signal=direct_sum,
        cross_section=cross_sum,
        algorithm=algorithm_name,
        metadata=meta,
        spin_up=spin_up_sum,
        spin_down=spin_dn_sum,
        spin_polarization=spin_pol_out,
    )
