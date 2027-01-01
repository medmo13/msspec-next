"""Elastic low-energy electron diffraction (LEED) interface."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import ArrayLike, NDArray

from msspec._capi import get_capi
from msspec.cluster import Cluster
from msspec.config import (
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
    validate_supported_options(cluster, config)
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

    imfp = _mfp_code(config.solver.mean_free_path)
    xmfp0 = 15.0 if config.solver.mfp_ang is None else float(config.solver.mfp_ang)
    legacy_flag = 1 if config.solver.parity_mode == ParityMode.LEGACY_COMPAT else 0
    iatts = 1 if config.surface_attenuation else 0

    capi = get_capi()
    ierr = int(
        capi.lib.msspec_leed_scan(
            len(cluster),
            capi.ffi.cast("double *", coords_f.ctypes.data),
            capi.ffi.cast("int32_t *", atypes.ctypes.data),
            float(z_surf),
            tmatrix.n_types,
            tmatrix.lmax_global,
            capi.ffi.cast("int32_t *", lmax_t.ctypes.data),
            float(tmatrix.k_wave.real),
            float(tmatrix.k_wave.imag),
            int(ipotc_use),
            capi.ffi.cast("double _Complex *", tl_f.ctypes.data),
            float(config.theta_in_deg),
            float(config.phi_in_deg),
            int(_ALGO_CODE[config.solver.algorithm]),
            int(config.solver.scattering_order),
            int(imfp),
            int(iatts),
            float(energy_ev),
            float(config.muffin_tin.interstitial_potential_ev),
            float(xmfp0),
            int(legacy_flag),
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
