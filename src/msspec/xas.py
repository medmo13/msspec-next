"""Dipole X-ray absorption spectroscopy (XAS / XANES / EXAFS) interface."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import ArrayLike, NDArray

from msspec._capi import (
    get_capi,
    pack_cluster_desc,
    pack_ped_desc,
    pack_solver_desc,
    pack_tmatrix_desc,
)
from msspec._common import ALGO_CODE, level_to_kappa_sel, mfp_code
from msspec.cluster import Cluster
from msspec.config import (
    ExchangeCorrelation,
    MeanFreePathModel,
    MSAlgorithm,
    MuffinTinConfig,
    ParityMode,
    PEDConfig,
    SolverConfig,
    TMatrixConfig,
    resolve_ipotc,
)
from msspec.data import edge_binding_energy, parse_level
from msspec.phagen import PotentialCache
from msspec.phagen_bridge import DiracTMatrixData, RadialData, TMatrixData
from msspec.xmcd import (
    XMCDResult as XMCDResult,
)
from msspec.xmcd import (
    XMCDSumRuleResult as XMCDSumRuleResult,
)
from msspec.xmcd import (
    run_xmcd as run_xmcd,
)
from msspec.xmcd import (
    xmcd_sum_rules as xmcd_sum_rules,
)


def _default_photon_energy_ev(
    cluster: Cluster, config: XASConfig, kinetic_energy_ev: float
) -> float:
    if config.photon_energy_ev is not None:
        return float(config.photon_energy_ev)
    z_abs = int(cluster.atoms.get_atomic_numbers()[cluster.absorber])
    try:
        e_edge = edge_binding_energy(z_abs, config.level)
    except (KeyError, ValueError):
        e_edge = 0.0
    return max(float(e_edge + kinetic_energy_ev), 1.0)


@dataclass(frozen=True, slots=True)
class XASConfig:
    """Configuration for dipole XAS / XANES / EXAFS calculations."""

    level: str
    polarization: str | tuple[complex, complex, complex] = "isotropic"
    muffin_tin: MuffinTinConfig = field(default_factory=MuffinTinConfig)
    tmatrix: TMatrixConfig = field(
        default_factory=lambda: TMatrixConfig(
            exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_REAL
        )
    )
    solver: SolverConfig = field(default_factory=SolverConfig)
    photon_energy_ev: float | None = None
    multipole: str = "E1"
    k_ph_dir_deg: tuple[float, float] = (0.0, 0.0)
    quadrupole_rad: complex | None = None
    flip_k_ph: bool = False

    def __post_init__(self) -> None:
        if self.multipole not in {"E1", "E2", "E1+E2"}:
            raise ValueError(f"multipole must be 'E1', 'E2', or 'E1+E2'; got {self.multipole!r}")

    def to_json(self, path: Path | str | None = None) -> str:
        """Serialize ``XASConfig`` to JSON (``schema_version = 1``)."""
        from msspec._io import dump_versioned_json

        return dump_versioned_json(self, path)

    @classmethod
    def from_json(cls, raw_or_path: Path | str) -> XASConfig:
        """Deserialize ``XASConfig`` from a JSON string or file path."""
        from msspec._io import decode_complex, load_versioned_json

        data = load_versioned_json(raw_or_path)
        pol = data.get("polarization", "isotropic")
        if isinstance(pol, list):
            p_tup = (decode_complex(pol[0]), decode_complex(pol[1]), decode_complex(pol[2]))
            pol_val: str | tuple[complex, complex, complex] = p_tup
        else:
            pol_val = str(pol)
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
        kp_raw = data.get("k_ph_dir_deg", (0.0, 0.0))
        qr_raw = data.get("quadrupole_rad")
        return cls(
            level=str(data["level"]),
            polarization=pol_val,
            muffin_tin=MuffinTinConfig(**mt_d),
            tmatrix=TMatrixConfig(**tm_d),
            solver=SolverConfig(**sv_d),
            photon_energy_ev=(
                None if data.get("photon_energy_ev") is None else float(data["photon_energy_ev"])
            ),
            multipole=str(data.get("multipole", "E1")),
            k_ph_dir_deg=(float(kp_raw[0]), float(kp_raw[1])),
            quadrupole_rad=None if qr_raw is None else decode_complex(qr_raw),
            flip_k_ph=bool(data.get("flip_k_ph", False)),
        )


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
            h5.attrs["msspec_schema_version"] = 1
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
    if config.solver.algorithm not in ALGO_CODE:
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
    imfp = mfp_code(config.solver.mean_free_path)
    xmfp0 = 15.0 if config.solver.mfp_ang is None else float(config.solver.mfp_ang)
    legacy_flag = 1 if config.solver.parity_mode == ParityMode.LEGACY_COMPAT else 0
    e_ph = _default_photon_energy_ev(cluster, config, kinetic_energy_ev)

    capi = get_capi()
    sig_p = capi.ffi.new("double *")
    sig0_p = capi.ffi.new("double *")
    clu_d, _k1 = pack_cluster_desc(
        capi,
        len(cluster),
        cluster.absorber + 1,
        z_surf,
        coords_f,
        atypes,
        uj2,
        ra_cutoff_atom=(
            None
            if cluster.ra_cutoff is None
            else np.ascontiguousarray(cluster.ra_cutoff, dtype=np.int32)
        ),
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
        gmres_restart=config.solver.gmres_restart,
        imfp=imfp,
        legacy_compat=legacy_flag,
        num_threads=config.solver.num_threads,
        ren_omega=config.solver.renorm_omega,
        gmres_tol=config.solver.gmres_tol,
        xmfp0=xmfp0,
    )
    e2_flags = 0
    rad_rel_e2: NDArray[np.complex128] | None = None
    if config.multipole in {"E2", "E1+E2"}:
        e2_flags |= 1
        if config.multipole == "E2":
            e2_flags |= 2
        if config.flip_k_ph:
            e2_flags |= 4
        q_val = 1.0 + 0.0j if config.quadrupole_rad is None else complex(config.quadrupole_rad)
        rad_rel_e2 = np.array([q_val, q_val], dtype=np.complex128)
    ped_d = pack_ped_desc(
        capi,
        li=li,
        lf1=lf1,
        lf2=lf2,
        istep_lf=istep_lf,
        e_kin=kinetic_energy_ev,
        e_photon=e_ph,
        v_int=config.muffin_tin.interstitial_potential_ev,
        rad_minus=rad_minus,
        rad_plus=rad_plus,
        irreg_minus=radial.irreg_minus,
        irreg_plus=radial.irreg_plus,
        rad_rel=rad_rel_e2,
        flags=e2_flags,
        th_lum_deg=float(config.k_ph_dir_deg[0]),
        ph_lum_deg=float(config.k_ph_dir_deg[1]),
    )
    ierr = int(
        capi.lib.msspec_xas_point(
            clu_d,
            tmat_d,
            sol_d,
            ped_d,
            int(pol_mode),
            capi.ffi.cast("double _Complex *", pol_c.ctypes.data),
            sig_p,
            sig0_p,
        )
    )
    if ierr != 0:
        raise RuntimeError(f"msspec_xas_point failed with ierr={ierr}")
    sig_val = float(sig_p[0])
    sig0_val = float(sig0_p[0])
    if sig_val < 0.0 or sig0_val < 0.0:
        warnings.warn(
            f"Negative XAS cross section (sigma={sig_val:.3e}, sigma0={sig0_val:.3e}) at "
            f"E_k={kinetic_energy_ev:.2f} eV with exchange_correlation="
            f"{config.tmatrix.exchange_correlation.value!r}. Low-energy complex optical "
            "potentials can violate unitarity (|S_l| > 1); consider "
            "ExchangeCorrelation.HEDIN_LUNDQVIST_REAL.",
            UserWarning,
            stacklevel=2,
        )
    return sig_val, sig0_val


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
    kap_sel = level_to_kappa_sel(config.level) if kappa_i_sel is None else int(kappa_i_sel)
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
    imfp = mfp_code(config.solver.mean_free_path)
    xmfp0 = 15.0 if config.solver.mfp_ang is None else float(config.solver.mfp_ang)
    legacy_flag = 1 if config.solver.parity_mode == ParityMode.LEGACY_COMPAT else 0
    e_ph = _default_photon_energy_ev(cluster, config, kinetic_energy_ev)

    algo_code = ALGO_CODE.get(config.solver.algorithm, 0)
    if algo_code not in (0, 2, 3, 5):
        raise ValueError(
            f"Dirac XAS supports MI, SE, RE, GMRES; got {config.solver.algorithm.value!r}"
        )

    capi = get_capi()
    sig_p = capi.ffi.new("double *")
    sig0_p = capi.ffi.new("double *")
    is_mag = dtmatrix.t_mat_mag is not None
    tl_buf = (
        np.asfortranarray(dtmatrix.t_mat_mag, dtype=np.complex128)
        if dtmatrix.t_mat_mag is not None
        else tl_f
    )
    clu_d, _k1 = pack_cluster_desc(
        capi,
        len(cluster),
        cluster.absorber + 1,
        z_surf,
        coords_f,
        atypes,
        uj2,
        ra_cutoff_atom=(
            None
            if cluster.ra_cutoff is None
            else np.ascontiguousarray(cluster.ra_cutoff, dtype=np.int32)
        ),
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
        num_threads=config.solver.num_threads,
        ren_omega=config.solver.renorm_omega,
        gmres_tol=config.solver.gmres_tol,
        xmfp0=xmfp0,
    )
    irreg_mag_buf = (
        None
        if dtmatrix.irreg_mag is None
        else np.asfortranarray(dtmatrix.irreg_mag, dtype=np.complex128)
    )
    e2_flags = 0
    rad_rel_base = (
        None
        if dtmatrix.rad_rel is None
        else np.ascontiguousarray(dtmatrix.rad_rel, dtype=np.complex128)
    )
    rad_rel_buf = rad_rel_base
    if config.multipole in ("E1+E2", "E2"):
        e2_flags |= 1
        if config.multipole == "E2":
            e2_flags |= 2
        if config.flip_k_ph:
            e2_flags |= 4
        q_val = 1.0 + 0.0j if config.quadrupole_rad is None else complex(config.quadrupole_rad)
        if rad_rel_base is not None and rad_rel_base.size >= 4:
            rad_rel_buf = np.concatenate(
                [rad_rel_base[:4], np.array([q_val, q_val], dtype=np.complex128)]
            )
        else:
            rad_rel_buf = np.array([q_val, q_val], dtype=np.complex128)
    ped_d = pack_ped_desc(
        capi,
        li=li,
        lf1=lf1,
        lf2=lf2,
        istep_lf=istep_lf,
        kappa_i_sel=kap_sel,
        e_kin=kinetic_energy_ev,
        e_photon=e_ph,
        v_int=config.muffin_tin.interstitial_potential_ev,
        th_lum_deg=config.k_ph_dir_deg[0],
        ph_lum_deg=config.k_ph_dir_deg[1],
        rad_minus=rad_minus,
        rad_plus=rad_plus,
        irreg_minus=dtmatrix.irreg_minus,
        irreg_plus=dtmatrix.irreg_plus,
        irreg_mag=irreg_mag_buf,
        rad_rel=rad_rel_buf,
        flags=e2_flags,
    )
    ierr = int(
        capi.lib.msspec_xas_dirac_point(
            clu_d,
            dtmat_d,
            sol_d,
            ped_d,
            int(pol_mode),
            capi.ffi.cast("double _Complex *", pol_c.ctypes.data),
            sig_p,
            sig0_p,
        )
    )
    if ierr != 0:
        raise RuntimeError(f"msspec_xas_dirac_point failed with ierr={ierr}")
    sig_val = float(sig_p[0])
    sig0_val = float(sig0_p[0])
    if sig_val < 0.0 or sig0_val < 0.0:
        warnings.warn(
            f"Negative Dirac XAS cross section (sigma={sig_val:.3e}, sigma0={sig0_val:.3e}) at "
            f"E_k={kinetic_energy_ev:.2f} eV with exchange_correlation="
            f"{config.tmatrix.exchange_correlation.value!r}. Low-energy complex optical "
            "potentials can violate unitarity (|S_l| > 1); consider "
            "ExchangeCorrelation.HEDIN_LUNDQVIST_REAL.",
            UserWarning,
            stacklevel=2,
        )
    return sig_val, sig0_val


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
    base_ped_cfg = PEDConfig(
        level=config.level,
        kinetic_energy_ev=float(en[0]),
        muffin_tin=config.muffin_tin,
        tmatrix=config.tmatrix,
        solver=config.solver,
    )
    use_mag = bool(config.muffin_tin.b_xc_ev or config.muffin_tin.magnetic_moments_mu_b)
    with PotentialCache(cluster, base_ped_cfg, lmaxt_override=lmaxt_override) as cache:
        for idx, ke_ev in enumerate(en):
            if use_dirac:
                clu_out, grp_arr, dmat = cache.eval_dirac(
                    float(ke_ev), lmaxt_override=lmaxt_override, magnetic=use_mag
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
                bundle = cache.eval_scalar(float(ke_ev), lmaxt_override=lmaxt_override)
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
