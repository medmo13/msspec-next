"""Auger electron diffraction (AED) interface."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from msspec._capi import get_capi, pack_cluster_desc, pack_solver_desc, pack_tmatrix_desc
from msspec._common import (
    ALGO_CODE,
    expand_cone_angles,
    extract_cluster_arrays,
    mfp_code,
)
from msspec.cluster import Cluster
from msspec.config import (
    DetectorConfig,
    MuffinTinConfig,
    ParityMode,
    PEDConfig,
    SolverConfig,
    TMatrixConfig,
    VibrationalConfig,
    resolve_ipotc,
)
from msspec.phagen import compute_potential_and_tmatrix
from msspec.phagen_bridge import TMatrixData
from msspec.results import PEDResult
from msspec.vibrations import resolve_vibrations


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
    vibrations: VibrationalConfig = field(default_factory=VibrationalConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)

    def __post_init__(self) -> None:
        if self.kinetic_energy_ev <= 0.0:
            raise ValueError("kinetic_energy_ev must be > 0")
        if self.l_emit < 0:
            raise ValueError("l_emit must be >= 0")

    def to_json(self, path: str | object | None = None) -> str:
        """Serialize ``AEDConfig`` to JSON (``schema_version = 1``)."""
        from pathlib import Path

        from msspec._io import dump_versioned_json

        return dump_versioned_json(self, None if path is None else Path(str(path)))

    @classmethod
    def from_json(cls, raw_or_path: str | object) -> AEDConfig:
        """Deserialize ``AEDConfig`` from a JSON string or file path."""
        from pathlib import Path

        from msspec._io import decode_complex, load_versioned_json
        from msspec.config import (
            ExchangeCorrelation,
            MeanFreePathModel,
            MSAlgorithm,
            ParityMode,
        )

        src = raw_or_path if isinstance(raw_or_path, Path) else str(raw_or_path)
        data = load_versioned_json(src)
        mt_d = dict(data.get("muffin_tin", {}))
        mag_dir = mt_d.get("mag_direction_deg", (0.0, 0.0))
        mt_d["mag_direction_deg"] = (
            {str(k): (float(v[0]), float(v[1])) for k, v in mag_dir.items()}
            if isinstance(mag_dir, dict)
            else (float(mag_dir[0]), float(mag_dir[1]))
        )
        tm_d = dict(data.get("tmatrix", {}))
        if "exchange_correlation" in tm_d:
            tm_d["exchange_correlation"] = ExchangeCorrelation(tm_d["exchange_correlation"])
        sv_d = dict(data.get("solver", {}))
        if "algorithm" in sv_d:
            sv_d["algorithm"] = MSAlgorithm(sv_d["algorithm"])
        if "mean_free_path" in sv_d:
            sv_d["mean_free_path"] = MeanFreePathModel(sv_d["mean_free_path"])
        if "parity_mode" in sv_d:
            sv_d["parity_mode"] = ParityMode(sv_d["parity_mode"])
        if "renorm_omega" in sv_d:
            sv_d["renorm_omega"] = decode_complex(sv_d["renorm_omega"])
        return cls(
            kinetic_energy_ev=float(data["kinetic_energy_ev"]),
            l_emit=int(data.get("l_emit", 0)),
            amp_emit=decode_complex(data.get("amp_emit", 1.0)),
            level=str(data.get("level", "2p")),
            muffin_tin=MuffinTinConfig(**mt_d),
            tmatrix=TMatrixConfig(**tm_d),
            detector=DetectorConfig(**data.get("detector", {})),
            vibrations=VibrationalConfig(**data.get("vibrations", {})),
            solver=SolverConfig(**sv_d),
        )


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
    if config.solver.algorithm not in ALGO_CODE:
        raise ValueError(f"Unsupported algorithm: {config.solver.algorithm.value!r}")
    ipotc_use = resolve_ipotc(ipotc, config.tmatrix.exchange_correlation)

    th = np.ascontiguousarray(theta_deg, dtype=np.float64)
    ph = np.ascontiguousarray(phi_deg, dtype=np.float64)
    if th.shape != ph.shape or th.ndim != 1 or th.size == 0:
        raise ValueError("theta_deg and phi_deg must be non-empty 1D arrays of matching length")

    coords_f = np.asfortranarray(cluster.atoms.get_positions().T, dtype=np.float64)
    atypes = np.ascontiguousarray(atom_types_1based, dtype=np.int32)
    cos_fwd, cos_bwd, ra_atom = extract_cluster_arrays(cluster)
    if z_surf is None:
        z_surf = float(np.max(cluster.atoms.get_positions()[:, 2]))

    tl_f = np.asfortranarray(tmatrix.tl, dtype=np.complex128)
    lmax_t = np.ascontiguousarray(tmatrix.lmax_type, dtype=np.int32)
    uj2, tl_f, idwsph_eff = resolve_vibrations(
        cluster, atypes, config.vibrations, tl_f, lmax_t, tmatrix.k_wave, idwsph, is_dirac=False
    )

    use_quad = (
        config.detector.average_sampling is not None
        and config.detector.angular_acceptance_deg > 0.0
    )
    if use_quad:
        assert config.detector.average_sampling is not None
        th_run, ph_run, q_weights = expand_cone_angles(
            th, ph, config.detector.angular_acceptance_deg, config.detector.average_sampling
        )
    else:
        th_run, ph_run, q_weights = th, ph, None

    direct = np.empty(th_run.size, dtype=np.float64)
    cross = np.empty(th_run.size, dtype=np.float64)

    imfp = mfp_code(config.solver.mean_free_path)
    xmfp0 = 15.0 if config.solver.mfp_ang is None else float(config.solver.mfp_ang)
    legacy_flag = 1 if config.solver.parity_mode == ParityMode.LEGACY_COMPAT else 0

    capi = get_capi()
    clu_d, _k1 = pack_cluster_desc(
        capi,
        len(cluster),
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
        algorithm=ALGO_CODE[config.solver.algorithm],
        n_scat=config.solver.scattering_order,
        i_ren=config.solver.renorm_mode,
        n_ren=config.solver.renorm_order,
        ce_ngr=config.solver.ce_group_size,
        ra_cutoff=config.solver.ra_cutoff,
        ra_cutoff_damping=config.solver.ra_cutoff_damping,
        imfp=imfp,
        legacy_compat=legacy_flag,
        idwsph=idwsph_eff,
        iatts=iatts,
        num_threads=config.solver.num_threads,
        ren_omega=config.solver.renorm_omega,
        xmfp0=xmfp0,
    )
    ierr = int(
        capi.lib.msspec_aed_scan(
            clu_d,
            tmat_d,
            sol_d,
            int(config.l_emit),
            float(config.amp_emit.real),
            float(config.amp_emit.imag),
            float(config.kinetic_energy_ev),
            float(config.muffin_tin.interstitial_potential_ev),
            int(th_run.size),
            capi.ffi.cast("double *", th_run.ctypes.data),
            capi.ffi.cast("double *", ph_run.ctypes.data),
            capi.ffi.cast("double *", direct.ctypes.data),
            capi.ffi.cast("double *", cross.ctypes.data),
        )
    )
    if ierr != 0:
        raise RuntimeError(f"msspec_aed_scan failed with ierr={ierr}")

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
        metadata={"spectroscopy": "AED", "l_emit": config.l_emit},
    )
    if not use_quad and config.detector.angular_acceptance_deg > 0.0:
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
        vibrations=config.vibrations,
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
