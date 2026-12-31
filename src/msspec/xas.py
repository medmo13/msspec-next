"""Dipole X-ray absorption spectroscopy (XAS / XANES / EXAFS) interface."""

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
    MeanFreePathModel,
    MSAlgorithm,
    MuffinTinConfig,
    ParityMode,
    PEDConfig,
    SolverConfig,
    TMatrixConfig,
    resolve_ipotc,
)
from msspec.data import parse_level
from msspec.ped import _ALGO_CODE, _level_to_kappa_sel, _mfp_code
from msspec.phagen import (
    compute_dirac_magnetic_potential_and_tmatrix,
    compute_dirac_potential_and_tmatrix,
    compute_potential_and_tmatrix,
)
from msspec.phagen_bridge import DiracTMatrixData, RadialData, TMatrixData


@dataclass(frozen=True, slots=True)
class XASConfig:
    """Configuration for dipole XAS / XANES / EXAFS calculations."""

    level: str
    polarization: str | tuple[complex, complex, complex] = "isotropic"
    muffin_tin: MuffinTinConfig = field(default_factory=MuffinTinConfig)
    tmatrix: TMatrixConfig = field(default_factory=TMatrixConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    photon_energy_ev: float | None = None


@dataclass(frozen=True, slots=True)
class XASResult:
    """Result of an XAS / XANES / EXAFS energy scan."""

    energies_ev: NDArray[np.float64]
    sigma: NDArray[np.float64]
    sigma0: NDArray[np.float64]
    algorithm: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            self.energies_ev.ndim != 1
            or self.sigma.shape != self.energies_ev.shape
            or self.sigma0.shape != self.energies_ev.shape
        ):
            raise ValueError("energies_ev, sigma, and sigma0 must be 1D arrays of matching shape")
        if (
            not np.all(np.isfinite(self.energies_ev))
            or not np.all(np.isfinite(self.sigma))
            or not np.all(np.isfinite(self.sigma0))
        ):
            raise ValueError("Non-finite values detected in XASResult")

    @property
    def chi_xafs(self) -> NDArray[np.float64]:
        """Return normalized EXAFS/XANES modulation ``(sigma - sigma0) / sigma0``."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                np.abs(self.sigma0) > 1e-30, (self.sigma - self.sigma0) / self.sigma0, 0.0
            )

    def to_hdf5(self, path: Path | str) -> Path:
        """Save XAS spectrum to a self-contained HDF5 file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out, "w") as h5:
            h5.create_dataset("energies_ev", data=self.energies_ev)
            h5.create_dataset("sigma", data=self.sigma)
            h5.create_dataset("sigma0", data=self.sigma0)
            h5.attrs["algorithm"] = self.algorithm
            h5.attrs["metadata_json"] = json.dumps(self.metadata, sort_keys=True)
        return out

    @classmethod
    def from_hdf5(cls, path: Path | str) -> XASResult:
        """Load an ``XASResult`` saved with ``to_hdf5``."""
        with h5py.File(Path(path), "r") as h5:
            energies = np.asarray(h5["energies_ev"], dtype=np.float64)
            sigma = np.asarray(h5["sigma"], dtype=np.float64)
            sigma0 = np.asarray(h5["sigma0"], dtype=np.float64)
            algorithm = str(h5.attrs["algorithm"])
            meta_raw = str(h5.attrs.get("metadata_json", "{}"))
        return cls(
            energies_ev=energies,
            sigma=sigma,
            sigma0=sigma0,
            algorithm=algorithm,
            metadata=json.loads(meta_raw),
        )

    def plot(self, output_path: Path | str | None = None) -> Any:
        """Plot total XAS cross section and atomic background."""
        import matplotlib

        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        ax.plot(self.energies_ev, self.sigma, lw=1.6, label="σ_XAS")
        ax.plot(self.energies_ev, self.sigma0, lw=1.2, ls="--", label="σ_0 (atomic)")
        ax.set_xlabel("Kinetic energy (eV)")
        ax.set_ylabel("Absorption cross section (a.u.)")
        ax.set_title(f"XAS ({self.algorithm})")
        ax.legend()
        fig.tight_layout()
        if output_path is not None:
            fig.savefig(output_path, dpi=180)
        return fig


def _resolve_pol(pol: str | tuple[complex, complex, complex]) -> tuple[int, NDArray[np.complex128]]:
    if isinstance(pol, str):
        key = pol.lower()
        if key == "isotropic":
            return 0, np.array([1.0 + 0.0j, 0.0j, 0.0j], dtype=np.complex128)
        preset = {
            "x": (1.0, 0.0, 0.0),
            "y": (0.0, 1.0, 0.0),
            "z": (0.0, 0.0, 1.0),
            "circular_left": (1.0 / np.sqrt(2.0), 1.0j / np.sqrt(2.0), 0.0),
            "circular_right": (1.0 / np.sqrt(2.0), -1.0j / np.sqrt(2.0), 0.0),
        }
        if key not in preset:
            raise ValueError(f"Unsupported XAS polarization: {pol!r}")
        return 1, np.asarray(preset[key], dtype=np.complex128)
    vec = np.asarray(pol, dtype=np.complex128)
    norm = float(np.linalg.norm(vec))
    if vec.shape != (3,) or norm == 0.0:
        raise ValueError("Custom polarization vector must be non-zero length-3")
    return 1, vec / norm


def run_xas_point(
    cluster: Cluster,
    atom_types_1based: NDArray[np.int32],
    tmatrix: TMatrixData,
    radial: RadialData,
    config: XASConfig,
    kinetic_energy_ev: float,
    *,
    initl: int = 2,
    ipotc: int | None = None,
    z_surf: float | None = None,
) -> tuple[float, float]:
    """Evaluate dipole XAS ``(sigma, sigma0)`` at a single energy from precomputed T-matrix."""
    if config.solver.algorithm == MSAlgorithm.GMRES:
        raise ValueError(
            "MSAlgorithm.GMRES is only supported in relativistic Dirac mode (run_xas_dirac_point)"
        )
    if config.solver.algorithm not in _ALGO_CODE:
        raise ValueError(f"Unsupported algorithm: {config.solver.algorithm.value!r}")
    ipotc_use = resolve_ipotc(ipotc, config.tmatrix.exchange_correlation)

    pol_mode, pol_vec = _resolve_pol(config.polarization)
    pol_c = np.ascontiguousarray(pol_vec, dtype=np.complex128)
    coords_f = np.asfortranarray(cluster.atoms.get_positions().T, dtype=np.float64)
    atypes = np.ascontiguousarray(atom_types_1based, dtype=np.int32)
    uj2 = (
        np.zeros(len(cluster), dtype=np.float64)
        if cluster.mean_square_vibration is None
        else np.ascontiguousarray(cluster.mean_square_vibration, dtype=np.float64)
    )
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
    imfp = _mfp_code(config.solver.mean_free_path)
    xmfp0 = 15.0 if config.solver.mfp_ang is None else float(config.solver.mfp_ang)
    legacy_flag = 1 if config.solver.parity_mode == ParityMode.LEGACY_COMPAT else 0
    e_ph = float(kinetic_energy_ev if config.photon_energy_ev is None else config.photon_energy_ev)

    capi = get_capi()
    sig_p = capi.ffi.new("double *")
    sig0_p = capi.ffi.new("double *")
    ierr = int(
        capi.lib.msspec_xas_point(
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
            int(li),
            int(lf1),
            int(lf2),
            int(istep_lf),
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
            float(kinetic_energy_ev),
            e_ph,
            float(config.muffin_tin.interstitial_potential_ev),
            float(xmfp0),
            float(rad_minus.real),
            float(rad_minus.imag),
            float(rad_plus.real),
            float(rad_plus.imag),
            int(pol_mode),
            capi.ffi.cast("double _Complex *", pol_c.ctypes.data),
            sig_p,
            sig0_p,
        )
    )
    if ierr != 0:
        raise RuntimeError(f"msspec_xas_point failed with ierr={ierr}")
    return float(sig_p[0]), float(sig0_p[0])


def run_xas_dirac_point(
    cluster: Cluster,
    atom_types_1based: NDArray[np.int32],
    dtmatrix: DiracTMatrixData,
    config: XASConfig,
    kinetic_energy_ev: float,
    *,
    kappa_i_sel: int | None = None,
    initl: int = 2,
    ipotc: int | None = None,
    z_surf: float | None = None,
) -> tuple[float, float]:
    """Evaluate full relativistic Dirac dipole XAS ``(sigma, sigma0)`` at a single energy."""
    ipotc_use = resolve_ipotc(ipotc, config.tmatrix.exchange_correlation)
    pol_mode, pol_vec = _resolve_pol(config.polarization)
    pol_c = np.ascontiguousarray(pol_vec, dtype=np.complex128)
    coords_f = np.asfortranarray(cluster.atoms.get_positions().T, dtype=np.float64)
    atypes = np.ascontiguousarray(atom_types_1based, dtype=np.int32)
    uj2 = (
        np.zeros(len(cluster), dtype=np.float64)
        if cluster.mean_square_vibration is None
        else np.ascontiguousarray(cluster.mean_square_vibration, dtype=np.float64)
    )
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
    imfp = _mfp_code(config.solver.mean_free_path)
    xmfp0 = 15.0 if config.solver.mfp_ang is None else float(config.solver.mfp_ang)
    legacy_flag = 1 if config.solver.parity_mode == ParityMode.LEGACY_COMPAT else 0
    e_ph = float(kinetic_energy_ev if config.photon_energy_ev is None else config.photon_energy_ev)

    algo_code = _ALGO_CODE.get(config.solver.algorithm, 0)
    if algo_code not in (0, 2, 3, 5):
        raise ValueError(
            f"Dirac XAS supports MI, SE, RE, GMRES; got {config.solver.algorithm.value!r}"
        )

    capi = get_capi()
    sig_p = capi.ffi.new("double *")
    sig0_p = capi.ffi.new("double *")
    if dtmatrix.t_mat_mag is not None:
        t_mag_f = np.asfortranarray(dtmatrix.t_mat_mag, dtype=np.complex128)
        ierr = int(
            capi.lib.msspec_xas_dirac_mag_point(
                len(cluster),
                cluster.absorber + 1,
                capi.ffi.cast("double *", coords_f.ctypes.data),
                capi.ffi.cast("int32_t *", atypes.ctypes.data),
                capi.ffi.cast("double *", uj2.ctypes.data),
                float(z_surf),
                dtmatrix.n_types,
                dtmatrix.lmax_global,
                capi.ffi.cast("int32_t *", lmax_t.ctypes.data),
                float(dtmatrix.k_wave.real),
                float(dtmatrix.k_wave.imag),
                int(ipotc_use),
                capi.ffi.cast("double _Complex *", t_mag_f.ctypes.data),
                int(li),
                int(lf1),
                int(lf2),
                int(istep_lf),
                int(kap_sel),
                int(imfp),
                int(algo_code),
                int(config.solver.scattering_order),
                int(config.solver.renorm_mode),
                int(config.solver.renorm_order),
                float(config.solver.renorm_omega.real),
                float(config.solver.renorm_omega.imag),
                int(config.solver.gmres_restart),
                float(config.solver.gmres_tol),
                int(legacy_flag),
                float(kinetic_energy_ev),
                e_ph,
                float(config.muffin_tin.interstitial_potential_ev),
                float(xmfp0),
                float(rad_minus.real),
                float(rad_minus.imag),
                float(rad_plus.real),
                float(rad_plus.imag),
                int(pol_mode),
                capi.ffi.cast("double _Complex *", pol_c.ctypes.data),
                sig_p,
                sig0_p,
            )
        )
    else:
        ierr = int(
            capi.lib.msspec_xas_dirac_point(
                len(cluster),
                cluster.absorber + 1,
                capi.ffi.cast("double *", coords_f.ctypes.data),
                capi.ffi.cast("int32_t *", atypes.ctypes.data),
                capi.ffi.cast("double *", uj2.ctypes.data),
                float(z_surf),
                dtmatrix.n_types,
                dtmatrix.lmax_global,
                capi.ffi.cast("int32_t *", lmax_t.ctypes.data),
                float(dtmatrix.k_wave.real),
                float(dtmatrix.k_wave.imag),
                int(ipotc_use),
                capi.ffi.cast("double _Complex *", tl_f.ctypes.data),
                int(li),
                int(lf1),
                int(lf2),
                int(istep_lf),
                int(kap_sel),
                int(imfp),
                int(algo_code),
                int(config.solver.scattering_order),
                int(config.solver.renorm_mode),
                int(config.solver.renorm_order),
                float(config.solver.renorm_omega.real),
                float(config.solver.renorm_omega.imag),
                int(config.solver.gmres_restart),
                float(config.solver.gmres_tol),
                int(legacy_flag),
                float(kinetic_energy_ev),
                e_ph,
                float(config.muffin_tin.interstitial_potential_ev),
                float(xmfp0),
                float(rad_minus.real),
                float(rad_minus.imag),
                float(rad_plus.real),
                float(rad_plus.imag),
                int(pol_mode),
                capi.ffi.cast("double _Complex *", pol_c.ctypes.data),
                sig_p,
                sig0_p,
            )
        )
    if ierr != 0:
        raise RuntimeError(f"msspec_xas_dirac_point failed with ierr={ierr}")
    return float(sig_p[0]), float(sig0_p[0])


def run_xas(
    cluster: Cluster,
    config: XASConfig,
    energies_ev: ArrayLike,
    *,
    initl: int = 2,
    ipotc: int | None = None,
    lmaxt_override: int | None = None,
) -> XASResult:
    """Run an end-to-end pure Fortran 2008+ XAS / XANES / EXAFS energy scan."""
    en = np.ascontiguousarray(energies_ev, dtype=np.float64)
    if en.ndim != 1 or en.size == 0 or np.any(en <= 0.0):
        raise ValueError("energies_ev must be a non-empty 1D array of positive values")

    use_dirac = config.muffin_tin.relativistic_mode == "dirac"
    sigma = np.empty(en.size, dtype=np.float64)
    sigma0 = np.empty(en.size, dtype=np.float64)
    for idx, ke_ev in enumerate(en):
        ped_cfg = PEDConfig(
            level=config.level,
            kinetic_energy_ev=float(ke_ev),
            muffin_tin=config.muffin_tin,
            tmatrix=config.tmatrix,
            solver=config.solver,
        )
        if use_dirac:
            if config.muffin_tin.b_xc_ev:
                clu_out, grp_arr, dmat = compute_dirac_magnetic_potential_and_tmatrix(
                    cluster, ped_cfg, lmaxt_override=lmaxt_override
                )
            else:
                clu_out, grp_arr, dmat = compute_dirac_potential_and_tmatrix(
                    cluster, ped_cfg, lmaxt_override=lmaxt_override
                )
            s_t, s_0 = run_xas_dirac_point(
                clu_out,
                grp_arr,
                dmat,
                config,
                float(ke_ev),
                initl=initl,
                ipotc=ipotc,
            )
        else:
            bundle = compute_potential_and_tmatrix(cluster, ped_cfg, lmaxt_override=lmaxt_override)
            s_t, s_0 = run_xas_point(
                bundle.cluster,
                bundle.atom_types_1based,
                bundle.tmatrix,
                bundle.radial,
                config,
                float(ke_ev),
                initl=initl,
                ipotc=ipotc,
            )
        sigma[idx] = s_t
        sigma0[idx] = s_0

    return XASResult(
        energies_ev=en,
        sigma=sigma,
        sigma0=sigma0,
        algorithm=f"Dirac-{config.solver.algorithm.value}"
        if use_dirac
        else config.solver.algorithm.value,
        metadata={
            "level": config.level,
            "polarization": str(config.polarization),
            "mean_free_path": MeanFreePathModel(config.solver.mean_free_path).value,
            "ms_algorithm": MSAlgorithm(config.solver.algorithm).value,
            "relativistic_mode": config.muffin_tin.relativistic_mode,
        },
    )


@dataclass(frozen=True, slots=True)
class XMCDResult:
    """Result of a magnetic Dirac X-ray magnetic circular dichroism (XMCD) scan."""

    energies_ev: NDArray[np.float64]
    sigma_plus: NDArray[np.float64]
    sigma_minus: NDArray[np.float64]
    algorithm: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            self.energies_ev.ndim != 1
            or self.sigma_plus.shape != self.energies_ev.shape
            or self.sigma_minus.shape != self.energies_ev.shape
        ):
            raise ValueError(
                "energies_ev, sigma_plus, and sigma_minus must be 1D arrays of matching shape"
            )
        if (
            not np.all(np.isfinite(self.energies_ev))
            or not np.all(np.isfinite(self.sigma_plus))
            or not np.all(np.isfinite(self.sigma_minus))
        ):
            raise ValueError("Non-finite values detected in XMCDResult")

    @property
    def xmcd(self) -> NDArray[np.float64]:
        """Return raw circular dichroism ``sigma_plus - sigma_minus``."""
        return self.sigma_plus - self.sigma_minus

    @property
    def xas_avg(self) -> NDArray[np.float64]:
        """Return helicity-averaged absorption ``0.5 * (sigma_plus + sigma_minus)``."""
        return 0.5 * (self.sigma_plus + self.sigma_minus)

    @property
    def asymmetry(self) -> NDArray[np.float64]:
        """Return normalized XMCD asymmetry ``(sigma+ - sigma-) / (0.5 * (sigma+ + sigma-))``."""
        avg = self.xas_avg
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.abs(avg) > 1e-30, self.xmcd / avg, 0.0)

    def to_hdf5(self, path: Path | str) -> Path:
        """Save XMCD arrays and metadata to HDF5."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out, "w") as h5:
            h5.create_dataset("energies_ev", data=self.energies_ev)
            h5.create_dataset("sigma_plus", data=self.sigma_plus)
            h5.create_dataset("sigma_minus", data=self.sigma_minus)
            h5.attrs["algorithm"] = self.algorithm
            h5.attrs["metadata_json"] = json.dumps(self.metadata, sort_keys=True)
        return out

    @classmethod
    def from_hdf5(cls, path: Path | str) -> XMCDResult:
        """Load an ``XMCDResult`` previously saved with ``to_hdf5``."""
        with h5py.File(Path(path), "r") as h5:
            energies = np.asarray(h5["energies_ev"], dtype=np.float64)
            s_p = np.asarray(h5["sigma_plus"], dtype=np.float64)
            s_m = np.asarray(h5["sigma_minus"], dtype=np.float64)
            algo = str(h5.attrs["algorithm"])
            meta_raw = str(h5.attrs.get("metadata_json", "{}"))
        return cls(
            energies_ev=energies,
            sigma_plus=s_p,
            sigma_minus=s_m,
            algorithm=algo,
            metadata=json.loads(meta_raw),
        )

    def plot(self, output_path: Path | str | None = None) -> Any:
        """Plot helicity-resolved XAS and XMCD spectra."""
        import matplotlib

        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True)
        ax1.plot(self.energies_ev, self.sigma_plus, lw=1.5, label="μ₊ (left)")
        ax1.plot(self.energies_ev, self.sigma_minus, lw=1.5, ls="--", label="μ₋ (right)")
        ax1.set_ylabel("Absorption cross section (a.u.)")
        ax1.legend()
        ax2.plot(self.energies_ev, self.xmcd, lw=1.6, color="#c0392b", label="XMCD (μ₊ − μ₋)")
        ax2.axhline(0.0, color="k", lw=0.7, ls=":")
        ax2.set_xlabel("Kinetic energy (eV)")
        ax2.set_ylabel("XMCD (a.u.)")
        ax2.legend()
        fig.tight_layout()
        if output_path is not None:
            fig.savefig(output_path, dpi=180)
        return fig


def run_xmcd(
    cluster: Cluster,
    config: XASConfig,
    energies_ev: ArrayLike,
    *,
    initl: int = 2,
    ipotc: int | None = None,
    lmaxt_override: int | None = None,
) -> XMCDResult:
    """Compute X-ray magnetic circular dichroism (XMCD) via magnetic Dirac scattering."""
    en = np.ascontiguousarray(energies_ev, dtype=np.float64)
    if en.ndim != 1 or en.size == 0 or np.any(en <= 0.0):
        raise ValueError("energies_ev must be a non-empty 1D array of positive values")

    # Build circular polarization basis perpendicular to magnetization direction
    th_m, ph_m = (float(np.deg2rad(x)) for x in config.muffin_tin.mag_direction_deg)
    e_theta = np.array([np.cos(th_m) * np.cos(ph_m), np.cos(th_m) * np.sin(ph_m), -np.sin(th_m)])
    e_phi = np.array([-np.sin(ph_m), np.cos(ph_m), 0.0])
    pol_p = (e_theta + 1.0j * e_phi) / np.sqrt(2.0)
    pol_m = (e_theta - 1.0j * e_phi) / np.sqrt(2.0)

    cfg_p = XASConfig(
        level=config.level,
        polarization=(complex(pol_p[0]), complex(pol_p[1]), complex(pol_p[2])),
        muffin_tin=config.muffin_tin,
        tmatrix=config.tmatrix,
        solver=config.solver,
        photon_energy_ev=config.photon_energy_ev,
    )
    cfg_m = XASConfig(
        level=config.level,
        polarization=(complex(pol_m[0]), complex(pol_m[1]), complex(pol_m[2])),
        muffin_tin=config.muffin_tin,
        tmatrix=config.tmatrix,
        solver=config.solver,
        photon_energy_ev=config.photon_energy_ev,
    )

    s_plus = np.empty(en.size, dtype=np.float64)
    s_minus = np.empty(en.size, dtype=np.float64)
    for idx, ke_ev in enumerate(en):
        ped_cfg = PEDConfig(
            level=config.level,
            kinetic_energy_ev=float(ke_ev),
            muffin_tin=config.muffin_tin,
            tmatrix=config.tmatrix,
            solver=config.solver,
        )
        clu_out, grp_arr, dmat = compute_dirac_magnetic_potential_and_tmatrix(
            cluster, ped_cfg, lmaxt_override=lmaxt_override
        )
        sp, _ = run_xas_dirac_point(
            clu_out, grp_arr, dmat, cfg_p, float(ke_ev), initl=initl, ipotc=ipotc
        )
        sm, _ = run_xas_dirac_point(
            clu_out, grp_arr, dmat, cfg_m, float(ke_ev), initl=initl, ipotc=ipotc
        )
        s_plus[idx] = sp
        s_minus[idx] = sm

    return XMCDResult(
        energies_ev=en,
        sigma_plus=s_plus,
        sigma_minus=s_minus,
        algorithm=f"Dirac-Mag-{config.solver.algorithm.value}",
        metadata={
            "level": config.level,
            "b_xc_ev": dict(config.muffin_tin.b_xc_ev),
            "mag_direction_deg": list(config.muffin_tin.mag_direction_deg),
        },
    )
