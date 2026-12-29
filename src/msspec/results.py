"""Typed result containers with HDF5 persistence and true stereographic plotting."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray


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

    def __post_init__(self) -> None:
        if not np.all(np.isfinite(self.direct_signal)):
            raise ValueError("Non-finite values detected in direct_signal")
        if not np.all(np.isfinite(self.cross_section)):
            raise ValueError("Non-finite values detected in cross_section")

    @property
    def modulation(self) -> NDArray[np.float64]:
        """Return anisotropy ``(I - I_mean) / I_mean``."""
        mean_val = float(np.mean(self.cross_section))
        if mean_val == 0.0:
            return np.zeros_like(self.cross_section)
        return (self.cross_section - mean_val) / mean_val

    def to_hdf5(self, path: Path | str) -> Path:
        """Save arrays and metadata to a self-contained HDF5 file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out, "w") as h5:
            h5.create_dataset("theta_deg", data=self.theta_deg)
            h5.create_dataset("phi_deg", data=self.phi_deg)
            h5.create_dataset("direct_signal", data=self.direct_signal)
            h5.create_dataset("cross_section", data=self.cross_section)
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
class EIGResult:
    """Result of a spectral-radius eigenvalue calculation."""

    spectral_radius: float
    n_iter: int
    converged: bool
    energy_ev: float | None = None
