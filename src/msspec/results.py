"""Typed result containers with HDF5 persistence and true stereographic plotting."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


@dataclass(frozen=True, slots=True)
class PEDResult:
    """Result of a PED/XPD/PhD calculation."""

    theta_deg: NDArray[np.float64]
    phi_deg: NDArray[np.float64]
    energy_ev: float
    direct_signal: NDArray[np.float64]
    cross_section: NDArray[np.float64]
    algorithm: str
    metadata: dict[str, Any] = field(default_factory=dict)
    spin_up: NDArray[np.float64] | None = None
    spin_down: NDArray[np.float64] | None = None
    spin_polarization: NDArray[np.float64] | None = None  # shape (3, n_pts): Px, Py, Pz

    def __post_init__(self) -> None:
        if not np.all(np.isfinite(self.direct_signal)):
            raise ValueError("Non-finite values detected in direct_signal")
        if not np.all(np.isfinite(self.cross_section)):
            raise ValueError("Non-finite values detected in cross_section")
        if self.spin_up is not None and not np.all(np.isfinite(self.spin_up)):
            raise ValueError("Non-finite values detected in spin_up")
        if self.spin_down is not None and not np.all(np.isfinite(self.spin_down)):
            raise ValueError("Non-finite values detected in spin_down")
        if self.spin_polarization is not None and not np.all(np.isfinite(self.spin_polarization)):
            raise ValueError("Non-finite values detected in spin_polarization")

    @property
    def modulation(self) -> NDArray[np.float64]:
        """Return anisotropy ``(I - I_mean) / I_mean``."""
        mean_val = float(np.mean(self.cross_section))
        if mean_val == 0.0:
            return np.zeros_like(self.cross_section)
        return (self.cross_section - mean_val) / mean_val

    def broaden(self, angular_acceptance_deg: float) -> PEDResult:
        """Apply spherical-distance Gaussian analyzer broadening with given FWHM in degrees.

        Uses great-circle separation between ``(theta_i, phi_i)`` and ``(theta_j, phi_j)``
        with ``sigma = angular_acceptance_deg / 2.354820045``. Returns ``self`` unchanged
        when ``angular_acceptance_deg <= 0.0``.
        """
        if angular_acceptance_deg < 0.0:
            raise ValueError("angular_acceptance_deg must be >= 0")
        if angular_acceptance_deg == 0.0 or self.theta_deg.size <= 1:
            return self

        sigma_rad = float(np.deg2rad(angular_acceptance_deg * _FWHM_TO_SIGMA))
        th = np.deg2rad(self.theta_deg)
        ph = np.deg2rad(self.phi_deg)
        sin_th = np.sin(th)
        vecs = np.column_stack((sin_th * np.cos(ph), sin_th * np.sin(ph), np.cos(th)))
        cos_alpha = np.clip(vecs @ vecs.T, -1.0, 1.0)
        alpha = np.arccos(cos_alpha)
        weights = np.exp(-0.5 * (alpha / sigma_rad) ** 2)
        weights /= np.sum(weights, axis=1, keepdims=True)

        meta = dict(self.metadata)
        meta["angular_acceptance_fwhm_deg"] = float(angular_acceptance_deg)
        s_up = None if self.spin_up is None else weights @ self.spin_up
        s_dn = None if self.spin_down is None else weights @ self.spin_down
        s_pol: NDArray[np.float64] | None = None
        if s_up is not None and s_dn is not None and self.spin_polarization is not None:
            tot_raw = self.spin_up + self.spin_down  # type: ignore[operator]
            tot_b = s_up + s_dn
            num_b = (self.spin_polarization * tot_raw) @ weights.T
            with np.errstate(divide="ignore", invalid="ignore"):
                s_pol = np.where(tot_b > 1e-30, num_b / tot_b, 0.0)
        return PEDResult(
            theta_deg=self.theta_deg.copy(),
            phi_deg=self.phi_deg.copy(),
            energy_ev=self.energy_ev,
            direct_signal=weights @ self.direct_signal,
            cross_section=weights @ self.cross_section,
            algorithm=self.algorithm,
            metadata=meta,
            spin_up=s_up,
            spin_down=s_dn,
            spin_polarization=s_pol,
        )

    def to_hdf5(self, path: Path | str) -> Path:
        """Save arrays and metadata to a self-contained HDF5 file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out, "w") as h5:
            h5.create_dataset("theta_deg", data=self.theta_deg)
            h5.create_dataset("phi_deg", data=self.phi_deg)
            h5.create_dataset("direct_signal", data=self.direct_signal)
            h5.create_dataset("cross_section", data=self.cross_section)
            if self.spin_up is not None:
                h5.create_dataset("spin_up", data=self.spin_up)
            if self.spin_down is not None:
                h5.create_dataset("spin_down", data=self.spin_down)
            if self.spin_polarization is not None:
                h5.create_dataset("spin_polarization", data=self.spin_polarization)
            h5.attrs["energy_ev"] = float(self.energy_ev)
            h5.attrs["algorithm"] = self.algorithm
            h5.attrs["metadata_json"] = json.dumps(self.metadata, sort_keys=True)
        return out

    @classmethod
    def from_hdf5(cls, path: Path | str) -> PEDResult:
        """Load a ``PEDResult`` previously saved with ``to_hdf5``."""
        with h5py.File(Path(path), "r") as h5:
            theta = np.asarray(h5["theta_deg"], dtype=np.float64)
            phi = np.asarray(h5["phi_deg"], dtype=np.float64)
            direct = np.asarray(h5["direct_signal"], dtype=np.float64)
            cross = np.asarray(h5["cross_section"], dtype=np.float64)
            spin_up = np.asarray(h5["spin_up"], dtype=np.float64) if "spin_up" in h5 else None
            spin_dn = np.asarray(h5["spin_down"], dtype=np.float64) if "spin_down" in h5 else None
            spin_pol = (
                np.asarray(h5["spin_polarization"], dtype=np.float64)
                if "spin_polarization" in h5
                else None
            )
            energy_ev = float(h5.attrs["energy_ev"])  # type: ignore[arg-type]
            algorithm = str(h5.attrs["algorithm"])
            meta_raw = str(h5.attrs.get("metadata_json", "{}"))
        return cls(
            theta_deg=theta,
            phi_deg=phi,
            energy_ev=energy_ev,
            direct_signal=direct,
            cross_section=cross,
            algorithm=algorithm,
            metadata=json.loads(meta_raw),
            spin_up=spin_up,
            spin_down=spin_dn,
            spin_polarization=spin_pol,
        )

    def plot(self, output_path: Path | str | None = None) -> Any:
        """Plot a 1D scan or true stereographic projection (``r = tan(theta / 2)``)."""
        import matplotlib

        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        unique_phi = np.unique(np.round(self.phi_deg, 6))
        if len(unique_phi) == 1:
            ax.plot(self.theta_deg, self.cross_section, label="Cross section", lw=1.6)
            ax.plot(self.theta_deg, self.direct_signal, label="Direct signal", ls="--", lw=1.2)
            ax.set_xlabel("Polar angle θ (°)")
            ax.set_ylabel("Intensity (a.u.)")
            ax.set_title(f"PED θ-scan ({self.algorithm}, E = {self.energy_ev:.1f} eV)")
            ax.legend()
        else:
            # True stereographic projection: r = tan(theta / 2)
            r = np.tan(np.deg2rad(self.theta_deg) / 2.0)
            ph = np.deg2rad(self.phi_deg)
            x = r * np.cos(ph)
            y = r * np.sin(ph)
            sc = ax.tricontourf(x, y, self.cross_section, levels=64, cmap="viridis")
            fig.colorbar(sc, ax=ax, label="Intensity (a.u.)")
            ax.set_aspect("equal")
            ax.set_xlabel("x = tan(θ/2) cos φ")
            ax.set_ylabel("y = tan(θ/2) sin φ")
            ax.set_title(f"PED stereogram ({self.algorithm}, E = {self.energy_ev:.1f} eV)")
        fig.tight_layout()
        if output_path is not None:
            fig.savefig(output_path, dpi=180)
        return fig


@dataclass(frozen=True, slots=True)
class EnergyScanResult:
    """Result of a fixed-angle photoelectron diffraction (PhD) kinetic-energy scan."""

    energies_ev: NDArray[np.float64]
    theta_deg: float
    phi_deg: float
    direct_signal: NDArray[np.float64]
    cross_section: NDArray[np.float64]
    algorithm: str
    metadata: dict[str, Any] = field(default_factory=dict)
    spin_up: NDArray[np.float64] | None = None
    spin_down: NDArray[np.float64] | None = None
    spin_polarization: NDArray[np.float64] | None = None  # shape (3, n_pts): Px, Py, Pz

    def __post_init__(self) -> None:
        if not np.all(np.isfinite(self.direct_signal)):
            raise ValueError("Non-finite values detected in direct_signal")
        if not np.all(np.isfinite(self.cross_section)):
            raise ValueError("Non-finite values detected in cross_section")
        if self.spin_up is not None and not np.all(np.isfinite(self.spin_up)):
            raise ValueError("Non-finite values detected in spin_up")
        if self.spin_down is not None and not np.all(np.isfinite(self.spin_down)):
            raise ValueError("Non-finite values detected in spin_down")
        if self.spin_polarization is not None and not np.all(np.isfinite(self.spin_polarization)):
            raise ValueError("Non-finite values detected in spin_polarization")
        if (
            self.energies_ev.shape != self.direct_signal.shape
            or self.energies_ev.shape != self.cross_section.shape
        ):
            raise ValueError("energies_ev, direct_signal, and cross_section must share shape")

    @property
    def modulation(self) -> NDArray[np.float64]:
        """Return anisotropy ``(I - I_mean) / I_mean``."""
        mean_val = float(np.mean(self.cross_section))
        if mean_val == 0.0:
            return np.zeros_like(self.cross_section)
        return (self.cross_section - mean_val) / mean_val

    def to_hdf5(self, path: Path | str) -> Path:
        """Save PhD energy-scan arrays and metadata to a self-contained HDF5 file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out, "w") as h5:
            h5.create_dataset("energies_ev", data=self.energies_ev)
            h5.create_dataset("direct_signal", data=self.direct_signal)
            h5.create_dataset("cross_section", data=self.cross_section)
            h5.attrs["theta_deg"] = float(self.theta_deg)
            h5.attrs["phi_deg"] = float(self.phi_deg)
            h5.attrs["algorithm"] = self.algorithm
            h5.attrs["metadata_json"] = json.dumps(self.metadata, sort_keys=True)
        return out

    @classmethod
    def from_hdf5(cls, path: Path | str) -> EnergyScanResult:
        """Load an ``EnergyScanResult`` previously saved with ``to_hdf5``."""
        with h5py.File(Path(path), "r") as h5:
            energies = np.asarray(h5["energies_ev"], dtype=np.float64)
            direct = np.asarray(h5["direct_signal"], dtype=np.float64)
            cross = np.asarray(h5["cross_section"], dtype=np.float64)
            theta_deg = float(h5.attrs["theta_deg"])  # type: ignore[arg-type]
            phi_deg = float(h5.attrs["phi_deg"])  # type: ignore[arg-type]
            algorithm = str(h5.attrs["algorithm"])
            meta_raw = str(h5.attrs.get("metadata_json", "{}"))
        return cls(
            energies_ev=energies,
            theta_deg=theta_deg,
            phi_deg=phi_deg,
            direct_signal=direct,
            cross_section=cross,
            algorithm=algorithm,
            metadata=json.loads(meta_raw),
        )


@dataclass(frozen=True, slots=True)
class EIGResult:
    """Result of a spectral-radius eigenvalue calculation."""

    spectral_radius: float
    n_iter: int
    converged: bool
    energy_ev: float | None = None
