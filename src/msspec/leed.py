"""Elastic low-energy electron diffraction (LEED) interface."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import ArrayLike, NDArray

from msspec._capi import get_capi, pack_cluster_desc, pack_solver_desc, pack_tmatrix_desc
from msspec._common import ALGO_CODE, mfp_code
from msspec.cluster import Cluster
from msspec.config import (
    MSAlgorithm,
    MuffinTinConfig,
    ParityMode,
    PEDConfig,
    SolverConfig,
    TMatrixConfig,
    resolve_ipotc,
)
from msspec.phagen import compute_potential_and_tmatrix
from msspec.phagen_bridge import TMatrixData
from msspec.results import _h5_float_attr


@dataclass(frozen=True, slots=True)
class LEEDConfig:
    """Configuration for finite-cluster elastic LEED calculations."""

    theta_in_deg: float = 0.0
    phi_in_deg: float = 0.0
    muffin_tin: MuffinTinConfig = field(default_factory=MuffinTinConfig)
    tmatrix: TMatrixConfig = field(default_factory=TMatrixConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    surface_attenuation: bool = True

    def to_json(self, path: Path | str | None = None) -> str:
        """Serialize ``LEEDConfig`` to JSON (``schema_version = 1``)."""
        from msspec._io import dump_versioned_json

        return dump_versioned_json(self, path)

    @classmethod
    def from_json(cls, raw_or_path: Path | str) -> LEEDConfig:
        """Deserialize ``LEEDConfig`` from a JSON string or file path."""
        from msspec._io import decode_complex, load_versioned_json
        from msspec.config import (
            ExchangeCorrelation,
            MeanFreePathModel,
            MSAlgorithm,
            ParityMode,
        )

        data = load_versioned_json(raw_or_path)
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
            theta_in_deg=float(data.get("theta_in_deg", 0.0)),
            phi_in_deg=float(data.get("phi_in_deg", 0.0)),
            muffin_tin=MuffinTinConfig(**mt_d),
            tmatrix=TMatrixConfig(**tm_d),
            solver=SolverConfig(**sv_d),
            surface_attenuation=bool(data.get("surface_attenuation", True)),
        )


@dataclass(frozen=True, slots=True)
class LEEDResult:
    """Result of an angular LEED diffraction scan."""

    theta_out_deg: NDArray[np.float64]
    phi_out_deg: NDArray[np.float64]
    energy_ev: float
    amplitude: NDArray[np.complex128]
    intensity: NDArray[np.float64]
    algorithm: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            self.theta_out_deg.ndim != 1
            or self.phi_out_deg.shape != self.theta_out_deg.shape
            or self.amplitude.shape != self.theta_out_deg.shape
            or self.intensity.shape != self.theta_out_deg.shape
        ):
            raise ValueError(
                "theta_out_deg, phi_out_deg, amplitude, and intensity must be 1D matching arrays"
            )
        if (
            not np.all(np.isfinite(self.theta_out_deg))
            or not np.all(np.isfinite(self.phi_out_deg))
            or not np.all(np.isfinite(self.intensity))
            or not np.all(np.isfinite(self.amplitude))
        ):
            raise ValueError("Non-finite values detected in LEEDResult")

    def to_hdf5(self, path: Path | str) -> Path:
        """Save LEED diffraction arrays to HDF5."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out, "w") as h5:
            h5.create_dataset("theta_out_deg", data=self.theta_out_deg)
            h5.create_dataset("phi_out_deg", data=self.phi_out_deg)
            h5.create_dataset("amplitude", data=self.amplitude)
            h5.create_dataset("intensity", data=self.intensity)
            h5.attrs["energy_ev"] = float(self.energy_ev)
            h5.attrs["algorithm"] = self.algorithm
            h5.attrs["msspec_schema_version"] = 1
            h5.attrs["metadata_json"] = json.dumps(self.metadata, sort_keys=True)
        return out

    @classmethod
    def from_hdf5(cls, path: Path | str) -> LEEDResult:
        """Load a ``LEEDResult`` previously saved with ``to_hdf5``."""
        with h5py.File(Path(path), "r") as h5:
            return cls(
                theta_out_deg=np.asarray(h5["theta_out_deg"], dtype=np.float64),
                phi_out_deg=np.asarray(h5["phi_out_deg"], dtype=np.float64),
                energy_ev=_h5_float_attr(h5.attrs, "energy_ev"),
                amplitude=np.asarray(h5["amplitude"], dtype=np.complex128),
                intensity=np.asarray(h5["intensity"], dtype=np.float64),
                algorithm=str(h5.attrs["algorithm"]),
                metadata=json.loads(str(h5.attrs.get("metadata_json", "{}"))),
            )

    def plot(self, output_path: Path | str | None = None) -> Any:
        """Plot a 1D LEED angular profile."""
        import matplotlib

        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        ax.plot(self.theta_out_deg, self.intensity, lw=1.6)
        ax.set_xlabel("Outgoing polar angle θ (°)")
        ax.set_ylabel("Elastic intensity |f|² (a.u.)")
        ax.set_title(f"LEED ({self.algorithm}, E = {self.energy_ev:.1f} eV)")
        fig.tight_layout()
        if output_path is not None:
            fig.savefig(output_path, dpi=180)
        return fig


def run_leed(
    cluster: Cluster,
    atom_types_1based: NDArray[np.int32],
    tmatrix: TMatrixData,
    config: LEEDConfig,
    energy_ev: float,
    theta_out_deg: ArrayLike,
    phi_out_deg: ArrayLike,
    *,
    ipotc: int | None = None,
    z_surf: float | None = None,
) -> LEEDResult:
    """Compute elastic LEED scattering amplitude and intensity from precomputed T-matrix."""
    if config.solver.algorithm not in {MSAlgorithm.MI, MSAlgorithm.SM, MSAlgorithm.SE}:
        raise ValueError(
            f"LEED currently supports MI, SM, or SE; got {config.solver.algorithm.value!r}"
        )
    ipotc_use = resolve_ipotc(ipotc, config.tmatrix.exchange_correlation)

    th = np.ascontiguousarray(theta_out_deg, dtype=np.float64)
    ph = np.ascontiguousarray(phi_out_deg, dtype=np.float64)
    if th.shape != ph.shape or th.ndim != 1 or th.size == 0:
        raise ValueError("theta_out_deg and phi_out_deg must be non-empty 1D matching arrays")

    coords_f = np.asfortranarray(cluster.atoms.get_positions().T, dtype=np.float64)
    atypes = np.ascontiguousarray(atom_types_1based, dtype=np.int32)
    if z_surf is None:
        z_surf = float(np.max(cluster.atoms.get_positions()[:, 2]))

    tl_f = np.asfortranarray(tmatrix.tl, dtype=np.complex128)
    lmax_t = np.ascontiguousarray(tmatrix.lmax_type, dtype=np.int32)
    amp_re = np.empty(th.size, dtype=np.float64)
    amp_im = np.empty(th.size, dtype=np.float64)
    intensity = np.empty(th.size, dtype=np.float64)

    imfp = mfp_code(config.solver.mean_free_path)
    xmfp0 = 15.0 if config.solver.mfp_ang is None else float(config.solver.mfp_ang)
    legacy_flag = 1 if config.solver.parity_mode == ParityMode.LEGACY_COMPAT else 0
    iatts = 1 if config.surface_attenuation else 0

    capi = get_capi()
    clu_d, _k1 = pack_cluster_desc(capi, len(cluster), 1, z_surf, coords_f, atypes)
    tmat_d, _k2 = pack_tmatrix_desc(
        capi, tmatrix.n_types, tmatrix.lmax_global, ipotc_use, tmatrix.k_wave, lmax_t, tl_f
    )
    sol_d = pack_solver_desc(
        capi,
        algorithm=ALGO_CODE[config.solver.algorithm],
        n_scat=config.solver.scattering_order,
        imfp=imfp,
        iatts=iatts,
        legacy_compat=legacy_flag,
        num_threads=config.solver.num_threads,
        xmfp0=xmfp0,
    )
    ierr = int(
        capi.lib.msspec_leed_scan(
            clu_d,
            tmat_d,
            sol_d,
            float(config.theta_in_deg),
            float(config.phi_in_deg),
            float(energy_ev),
            float(config.muffin_tin.interstitial_potential_ev),
            int(th.size),
            capi.ffi.cast("double *", th.ctypes.data),
            capi.ffi.cast("double *", ph.ctypes.data),
            capi.ffi.cast("double *", amp_re.ctypes.data),
            capi.ffi.cast("double *", amp_im.ctypes.data),
            capi.ffi.cast("double *", intensity.ctypes.data),
        )
    )
    if ierr != 0:
        raise RuntimeError(f"msspec_leed_scan failed with ierr={ierr}")

    return LEEDResult(
        theta_out_deg=th,
        phi_out_deg=ph,
        energy_ev=float(energy_ev),
        amplitude=amp_re + 1.0j * amp_im,
        intensity=intensity,
        algorithm=config.solver.algorithm.value,
        metadata={
            "theta_in_deg": float(config.theta_in_deg),
            "phi_in_deg": float(config.phi_in_deg),
            "surface_attenuation": config.surface_attenuation,
        },
    )


def scan_leed_iv(
    cluster: Cluster,
    config: LEEDConfig,
    energies_ev: ArrayLike,
    theta_out_deg: float = 0.0,
    phi_out_deg: float = 0.0,
    *,
    level: str = "2p",
    ipotc: int | None = None,
    lmaxt_override: int | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute a LEED I(V) curve at fixed outgoing direction using pure F2008+ ``phagen``."""
    en = np.ascontiguousarray(energies_ev, dtype=np.float64)
    if en.ndim != 1 or en.size == 0 or np.any(en <= 0.0):
        raise ValueError("energies_ev must be a non-empty 1D array of positive values")

    intens = np.empty(en.size, dtype=np.float64)
    th = np.array([float(theta_out_deg)], dtype=np.float64)
    ph = np.array([float(phi_out_deg)], dtype=np.float64)
    for idx, e_ev in enumerate(en):
        ped_cfg = PEDConfig(
            level=level,
            kinetic_energy_ev=float(e_ev),
            muffin_tin=config.muffin_tin,
            tmatrix=config.tmatrix,
            solver=config.solver,
        )
        bundle = compute_potential_and_tmatrix(cluster, ped_cfg, lmaxt_override=lmaxt_override)
        res = run_leed(
            bundle.cluster,
            bundle.atom_types_1based,
            bundle.tmatrix,
            config,
            float(e_ev),
            th,
            ph,
            ipotc=ipotc,
        )
        intens[idx] = float(res.intensity[0])
    return en, intens
