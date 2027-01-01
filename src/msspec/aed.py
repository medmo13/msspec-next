"""Auger electron diffraction (AED) interface."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from msspec._capi import get_capi
from msspec.cluster import Cluster
from msspec.config import (
    DetectorConfig,
    MSAlgorithm,
    MuffinTinConfig,
    ParityMode,
    PEDConfig,
    SolverConfig,
    TMatrixConfig,
    resolve_ipotc,
    validate_supported_options,
)
from msspec.ped import _ALGO_CODE, _mfp_code
from msspec.phagen import compute_potential_and_tmatrix
from msspec.phagen_bridge import TMatrixData
from msspec.results import PEDResult


@dataclass(frozen=True, slots=True)
class AEDConfig:
    """Configuration for Auger electron diffraction (AED) scans."""

    kinetic_energy_ev: float
    l_emit: int = 0
    amp_emit: complex = 1.0 + 0.0j
    level: str = "2p"
    muffin_tin: MuffinTinConfig = field(default_factory=MuffinTinConfig)
    tmatrix: TMatrixConfig = field(default_factory=TMatrixConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)

    def __post_init__(self) -> None:
        if self.kinetic_energy_ev <= 0.0:
            raise ValueError("kinetic_energy_ev must be > 0")
        if self.l_emit < 0:
            raise ValueError("l_emit must be >= 0")


def run_aed(
    cluster: Cluster,
    atom_types_1based: NDArray[np.int32],
    tmatrix: TMatrixData,
    config: AEDConfig,
    theta_deg: ArrayLike,
    phi_deg: ArrayLike,
    *,
    ipotc: int | None = None,
    z_surf: float | None = None,
    idwsph: int = 0,
    iatts: int = 1,
) -> PEDResult:
    """Run an AED scan from a precomputed T-matrix."""
    validate_supported_options(cluster, config)
    if config.solver.algorithm == MSAlgorithm.GMRES:
        raise ValueError("MSAlgorithm.GMRES is not supported for scalar AED")
    if config.solver.algorithm not in _ALGO_CODE:
        raise ValueError(f"Unsupported algorithm: {config.solver.algorithm.value!r}")
    ipotc_use = resolve_ipotc(ipotc, config.tmatrix.exchange_correlation)

    th = np.ascontiguousarray(theta_deg, dtype=np.float64)
    ph = np.ascontiguousarray(phi_deg, dtype=np.float64)
    if th.shape != ph.shape or th.ndim != 1 or th.size == 0:
        raise ValueError("theta_deg and phi_deg must be non-empty 1D arrays of matching length")

    coords_f = np.asfortranarray(cluster.atoms.get_positions().T, dtype=np.float64)
    atypes = np.ascontiguousarray(atom_types_1based, dtype=np.int32)
    uj2 = (
        np.zeros(len(cluster), dtype=np.float64)
        if cluster.mean_square_vibration is None
        else np.ascontiguousarray(cluster.mean_square_vibration, dtype=np.float64)
    )
    if z_surf is None:
        z_surf = float(np.max(cluster.atoms.get_positions()[:, 2]))

    tl_f = np.asfortranarray(tmatrix.tl, dtype=np.complex128)
    lmax_t = np.ascontiguousarray(tmatrix.lmax_type, dtype=np.int32)
    direct = np.empty(th.size, dtype=np.float64)
    cross = np.empty(th.size, dtype=np.float64)

    imfp = _mfp_code(config.solver.mean_free_path)
    xmfp0 = 15.0 if config.solver.mfp_ang is None else float(config.solver.mfp_ang)
    legacy_flag = 1 if config.solver.parity_mode == ParityMode.LEGACY_COMPAT else 0

    capi = get_capi()
    ierr = int(
        capi.lib.msspec_aed_scan(
            len(cluster),
            cluster.absorber + 1,
            capi.ffi.cast("double *", coords_f.ctypes.data),
            capi.ffi.cast("int32_t *", atypes.ctypes.data),
            capi.ffi.cast("double *", uj2.ctypes.data),
            float(z_surf),
            tmatrix.n_types,
            tmatrix.lmax_global,
            capi.ffi.cast("int32_t *", lmax_t.ctypes.data),
            float(tmatrix.k_wave.real),
            float(tmatrix.k_wave.imag),
            int(ipotc_use),
            capi.ffi.cast("double _Complex *", tl_f.ctypes.data),
            int(config.l_emit),
            float(config.amp_emit.real),
            float(config.amp_emit.imag),
            int(imfp),
            int(_ALGO_CODE[config.solver.algorithm]),
            int(config.solver.scattering_order),
            int(config.solver.renorm_mode),
            int(config.solver.renorm_order),
            float(config.solver.renorm_omega.real),
            float(config.solver.renorm_omega.imag),
            int(config.solver.ce_group_size),
            int(config.solver.ra_cutoff),
            int(legacy_flag),
            int(idwsph),
            int(iatts),
            float(config.kinetic_energy_ev),
            float(config.muffin_tin.interstitial_potential_ev),
            float(xmfp0),
            int(th.size),
            capi.ffi.cast("double *", th.ctypes.data),
            capi.ffi.cast("double *", ph.ctypes.data),
            capi.ffi.cast("double *", direct.ctypes.data),
            capi.ffi.cast("double *", cross.ctypes.data),
        )
    )
    if ierr != 0:
        raise RuntimeError(f"msspec_aed_scan failed with ierr={ierr}")

    result = PEDResult(
        theta_deg=th,
        phi_deg=ph,
        energy_ev=config.kinetic_energy_ev,
        direct_signal=direct,
        cross_section=cross,
        algorithm=config.solver.algorithm.value,
        metadata={"spectroscopy": "AED", "l_emit": config.l_emit},
    )
    if config.detector.angular_acceptance_deg > 0.0:
        return result.broaden(config.detector.angular_acceptance_deg)
    return result


def run_aed_from_atoms(
    cluster: Cluster,
    config: AEDConfig,
    theta_deg: ArrayLike,
    phi_deg: ArrayLike,
    *,
    ipotc: int | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    lmaxt_override: int | None = None,
) -> PEDResult:
    """End-to-end pure Fortran 2008+ AED scan from a ``Cluster``."""
    ped_cfg = PEDConfig(
        level=config.level,
        kinetic_energy_ev=config.kinetic_energy_ev,
        muffin_tin=config.muffin_tin,
        tmatrix=config.tmatrix,
        detector=config.detector,
        solver=config.solver,
    )
    bundle = compute_potential_and_tmatrix(cluster, ped_cfg, lmaxt_override=lmaxt_override)
    return run_aed(
        bundle.cluster,
        bundle.atom_types_1based,
        bundle.tmatrix,
        config,
        theta_deg,
        phi_deg,
        ipotc=ipotc,
        idwsph=idwsph,
        iatts=iatts,
    )


def scan_aed_theta(
    cluster: Cluster,
    config: AEDConfig,
    theta_deg: ArrayLike,
    phi_deg: float = 0.0,
    *,
    ipotc: int | None = None,
    lmaxt_override: int | None = None,
) -> PEDResult:
    """Run a 1D polar AED scan at fixed azimuth ``phi_deg``."""
    th = np.ascontiguousarray(theta_deg, dtype=np.float64)
    ph = np.full_like(th, float(phi_deg))
    return run_aed_from_atoms(cluster, config, th, ph, ipotc=ipotc, lmaxt_override=lmaxt_override)


def scan_aed_stereogram(
    cluster: Cluster,
    config: AEDConfig,
    theta_max_deg: float = 70.0,
    dtheta_deg: float = 4.0,
    *,
    equal_solid_angle: bool = True,
    ipotc: int | None = None,
    lmaxt_override: int | None = None,
) -> PEDResult:
    """Run a 2D hemisphere AED stereographic scan."""
    n_rings = int(np.floor(theta_max_deg / dtheta_deg + 1e-9))
    thetas_grid = np.linspace(0.0, n_rings * dtheta_deg, n_rings + 1)
    th_list: list[float] = []
    ph_list: list[float] = []
    for th_val in thetas_grid:
        if th_val <= 1e-9:
            th_list.append(0.0)
            ph_list.append(0.0)
            continue
        n_phi = (
            max(1, round((360.0 / dtheta_deg) * float(np.sin(np.deg2rad(th_val)))))
            if equal_solid_angle
            else max(1, round(360.0 / dtheta_deg))
        )
        for ph_val in np.linspace(0.0, 360.0, n_phi, endpoint=False):
            th_list.append(float(th_val))
            ph_list.append(float(ph_val))
    return run_aed_from_atoms(
        cluster,
        config,
        np.asarray(th_list, dtype=np.float64),
        np.asarray(ph_list, dtype=np.float64),
        ipotc=ipotc,
        lmaxt_override=lmaxt_override,
    )
