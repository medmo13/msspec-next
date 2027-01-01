"""X-ray magnetic circular dichroism (XMCD) spectra and Thole-Carra-Chen sum rules."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
from ase.data import chemical_symbols
from numpy.typing import ArrayLike, NDArray

from msspec._common import resolve_site_mag_direction_deg
from msspec.cluster import Cluster
from msspec.config import PEDConfig
from msspec.phagen import PotentialCache

if TYPE_CHECKING:
    from msspec.xas import XASConfig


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
            h5.attrs["msspec_schema_version"] = 1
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
    potential: Any | None = None,
    energy_reference: str = "vacuum",
) -> XMCDResult:
    """Compute X-ray magnetic circular dichroism (XMCD) via magnetic Dirac scattering."""
    from msspec.xas import XASConfig, run_xas_dirac_point

    if energy_reference not in {"vacuum", "fermi"}:
        raise ValueError(f"energy_reference must be 'vacuum' or 'fermi', got {energy_reference!r}")
    if energy_reference == "fermi" and potential is None:
        raise ValueError("energy_reference='fermi' requires an external SpinResolvedPotential")
    en = np.ascontiguousarray(energies_ev, dtype=np.float64)
    if en.ndim != 1 or en.size == 0:
        raise ValueError("energies_ev must be a non-empty 1D array")
    if potential is None and np.any(en <= 0.0):
        raise ValueError("energies_ev must be a non-empty 1D array of positive values")

    z_abs = int(cluster.atoms.get_atomic_numbers()[cluster.absorber])
    sym_abs = chemical_symbols[z_abs]
    lbl_abs = cluster.site_labels[cluster.absorber] if cluster.site_labels is not None else sym_abs
    th_m_deg, ph_m_deg = resolve_site_mag_direction_deg(
        config.muffin_tin.mag_direction_deg, lbl_abs, sym_abs
    )
    th_m, ph_m = float(np.deg2rad(th_m_deg)), float(np.deg2rad(ph_m_deg))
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
    cache: PotentialCache | None = None
    try:
        if potential is None:
            init_cfg = PEDConfig(
                level=config.level,
                kinetic_energy_ev=max(float(en[0]), 1e-3),
                muffin_tin=config.muffin_tin,
                tmatrix=config.tmatrix,
                solver=config.solver,
            )
            cache = PotentialCache(cluster, init_cfg, lmaxt_override=lmaxt_override)
        for idx, ke_ev in enumerate(en):
            ke_f = float(ke_ev)
            ke_pos = max(ke_f, 1e-3)
            if potential is not None:
                from msspec.phagen import RY_TO_EV
                from msspec.potential import compute_dirac_tmatrix_from_potential

                ped_cfg = PEDConfig(
                    level=config.level,
                    kinetic_energy_ev=ke_pos,
                    muffin_tin=config.muffin_tin,
                    tmatrix=config.tmatrix,
                    solver=config.solver,
                )
                e_ry = (
                    float(potential.e_fermi_ry) + ke_f / RY_TO_EV
                    if energy_reference == "fermi"
                    else ke_f / RY_TO_EV
                )
                clu_out, grp_arr, dmat = compute_dirac_tmatrix_from_potential(
                    cluster, potential, ped_cfg, e_ry, lmaxt_override=lmaxt_override
                )
            else:
                assert cache is not None
                clu_out, grp_arr, dmat = cache.eval_dirac(
                    ke_pos, lmaxt_override=lmaxt_override, magnetic=True
                )
            sp, _ = run_xas_dirac_point(
                clu_out, grp_arr, dmat, cfg_p, ke_pos, initl=initl, ipotc=ipotc
            )
            sm, _ = run_xas_dirac_point(
                clu_out, grp_arr, dmat, cfg_m, ke_pos, initl=initl, ipotc=ipotc
            )
            s_plus[idx] = sp
            s_minus[idx] = sm
    finally:
        if cache is not None:
            cache.close()

    mag_dir_meta: list[float] | dict[str, list[float]]
    if isinstance(config.muffin_tin.mag_direction_deg, dict):
        mag_dir_meta = {
            k: [float(v[0]), float(v[1])] for k, v in config.muffin_tin.mag_direction_deg.items()
        }
    else:
        mag_dir_meta = list(config.muffin_tin.mag_direction_deg)

    meta: dict[str, Any] = {
        "level": config.level,
        "b_xc_ev": dict(config.muffin_tin.b_xc_ev),
        "magnetic_moments_mu_b": dict(config.muffin_tin.magnetic_moments_mu_b),
        "mag_direction_deg": mag_dir_meta,
        "energy_reference": energy_reference,
    }
    if potential is not None:
        meta["external_potential"] = True
        meta["e_fermi_ry"] = float(potential.e_fermi_ry)
    return XMCDResult(
        energies_ev=en,
        sigma_plus=s_plus,
        sigma_minus=s_minus,
        algorithm=f"Dirac-Mag-{config.solver.algorithm.value}",
        metadata=meta,
    )


@dataclass(frozen=True, slots=True)
class XMCDSumRuleResult:
    """Orbital, effective spin, and dipole-corrected spin moments from L2,3 XMCD sum rules."""

    p: float
    q: float
    r: float
    n_holes: float
    polarization_degree: float
    m_orb_mu_b: float
    m_spin_eff_mu_b: float
    m_orb_over_m_spin: float
    t_z_mu_b: float = 0.0
    m_spin_mu_b: float = 0.0

    def to_hdf5(self, path: Path | str) -> Path:
        """Save ``XMCDSumRuleResult`` to HDF5 (``msspec_schema_version = 1``)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out, "w") as h5:
            h5.attrs["msspec_schema_version"] = 1
            for name in (
                "p",
                "q",
                "r",
                "n_holes",
                "polarization_degree",
                "m_orb_mu_b",
                "m_spin_eff_mu_b",
                "m_orb_over_m_spin",
                "t_z_mu_b",
                "m_spin_mu_b",
            ):
                h5.attrs[name] = float(getattr(self, name))
        return out

    @classmethod
    def from_hdf5(cls, path: Path | str) -> XMCDSumRuleResult:
        """Load an ``XMCDSumRuleResult`` previously saved with ``to_hdf5``."""
        with h5py.File(Path(path), "r") as h5:
            return cls(
                p=float(np.asarray(h5.attrs["p"]).item()),
                q=float(np.asarray(h5.attrs["q"]).item()),
                r=float(np.asarray(h5.attrs["r"]).item()),
                n_holes=float(np.asarray(h5.attrs["n_holes"]).item()),
                polarization_degree=float(
                    np.asarray(h5.attrs.get("polarization_degree", 1.0)).item()
                ),
                m_orb_mu_b=float(np.asarray(h5.attrs["m_orb_mu_b"]).item()),
                m_spin_eff_mu_b=float(np.asarray(h5.attrs["m_spin_eff_mu_b"]).item()),
                m_orb_over_m_spin=float(np.asarray(h5.attrs["m_orb_over_m_spin"]).item()),
                t_z_mu_b=float(np.asarray(h5.attrs.get("t_z_mu_b", 0.0)).item()),
                m_spin_mu_b=float(np.asarray(h5.attrs.get("m_spin_mu_b", 0.0)).item()),
            )


def xmcd_sum_rules(
    l3: XMCDResult,
    l2: XMCDResult,
    *,
    n_holes: float,
    polarization_degree: float = 1.0,
    step_edge_subtract: bool = True,
    step_edge_mode: str = "auto",
    t_z_mu_b: float = 0.0,
    continuum_baseline: (
        tuple[XMCDResult, XMCDResult] | tuple[NDArray[np.float64], NDArray[np.float64]] | None
    ) = None,
) -> XMCDSumRuleResult:
    """Apply the Thole-Carra-Chen L2,3 XMCD sum rules to extract m_orb and m_spin_eff.

    Uses the standard Chen et al. (PRL 75, 152 (1995)) convention with optional magnetic
    dipole term ``<T_z>`` (``m_spin = m_spin_eff - 7 * t_z_mu_b``) and optional
    non-magnetic ``continuum_baseline`` subtraction (``step_edge_mode="baseline"``).
    """
    if n_holes <= 0.0:
        raise ValueError(f"n_holes must be > 0, got {n_holes}")
    if not (0.0 < polarization_degree <= 1.0):
        raise ValueError(f"polarization_degree must be in (0, 1], got {polarization_degree}")
    if l3.energies_ev.size < 2 or l2.energies_ev.size < 2:
        raise ValueError("Both L3 and L2 XMCD spectra must contain at least 2 energy points")
    if step_edge_mode not in {"auto", "combined", "separate_edges", "none", "baseline"}:
        raise ValueError(
            "step_edge_mode must be one of 'auto', 'combined', 'separate_edges', 'none', "
            f"'baseline'; got {step_edge_mode!r}"
        )
    if step_edge_mode == "baseline" and continuum_baseline is None:
        raise ValueError("continuum_baseline is required when step_edge_mode='baseline'")

    if step_edge_mode == "auto":
        if continuum_baseline is not None:
            mode = "baseline"
        else:
            mode = "combined" if step_edge_subtract else "none"
    else:
        mode = step_edge_mode

    p_raw = float(np.trapezoid(l3.xmcd, l3.energies_ev))
    q_raw = p_raw + float(np.trapezoid(l2.xmcd, l2.energies_ev))
    p_val = p_raw / float(polarization_degree)
    q_val = q_raw / float(polarization_degree)

    s3 = l3.sigma_plus + l3.sigma_minus
    s2 = l2.sigma_plus + l2.sigma_minus
    if mode == "baseline":
        assert continuum_baseline is not None
        b3, b2 = continuum_baseline
        if isinstance(b3, XMCDResult):
            s3_base = b3.sigma_plus + b3.sigma_minus
        else:
            s3_base = 2.0 * np.asarray(b3, dtype=np.float64)
        if isinstance(b2, XMCDResult):
            s2_base = b2.sigma_plus + b2.sigma_minus
        else:
            s2_base = 2.0 * np.asarray(b2, dtype=np.float64)
        if s3_base.shape != s3.shape or s2_base.shape != s2.shape:
            raise ValueError("continuum_baseline shapes must match L3 and L2 spectra")
        s3 = s3 - s3_base
        s2 = s2 - s2_base
    elif mode == "combined":
        h_low = float(s3[0])
        h_high = float(s2[-1])
        if h_high > h_low:
            jump = h_high - h_low
            ec3 = float(l3.energies_ev[int(np.argmax(s3))])
            ec2 = float(l2.energies_ev[int(np.argmax(s2))])
            w3 = max(0.05 * float(l3.energies_ev[-1] - l3.energies_ev[0]), 1e-6)
            w2 = max(0.05 * float(l2.energies_ev[-1] - l2.energies_ev[0]), 1e-6)
            step3 = h_low + (2.0 / 3.0) * jump * (
                0.5 + np.arctan((l3.energies_ev - ec3) / w3) / np.pi
            )
            step2 = (
                h_low
                + (2.0 / 3.0) * jump
                + (1.0 / 3.0) * jump * (0.5 + np.arctan((l2.energies_ev - ec2) / w2) / np.pi)
            )
            s3 = s3 - step3
            s2 = s2 - step2
    elif mode == "separate_edges":
        h3_lo, h3_hi = float(s3[0]), float(s3[-1])
        if h3_hi > h3_lo:
            ec3 = float(l3.energies_ev[int(np.argmax(s3))])
            w3 = max(0.05 * float(l3.energies_ev[-1] - l3.energies_ev[0]), 1e-6)
            step3 = h3_lo + (h3_hi - h3_lo) * (0.5 + np.arctan((l3.energies_ev - ec3) / w3) / np.pi)
            s3 = s3 - step3
        h2_lo, h2_hi = float(s2[0]), float(s2[-1])
        if h2_hi > h2_lo:
            ec2 = float(l2.energies_ev[int(np.argmax(s2))])
            w2 = max(0.05 * float(l2.energies_ev[-1] - l2.energies_ev[0]), 1e-6)
            step2 = h2_lo + (h2_hi - h2_lo) * (0.5 + np.arctan((l2.energies_ev - ec2) / w2) / np.pi)
            s2 = s2 - step2

    r_val = float(np.trapezoid(s3, l3.energies_ev)) + float(np.trapezoid(s2, l2.energies_ev))
    if abs(r_val) <= 1e-30:
        raise ValueError("Total isotropic XAS integral r is zero; sum rules are undefined")

    m_orb = -4.0 * q_val * float(n_holes) / (3.0 * r_val)
    m_spin_eff = -(6.0 * p_val - 4.0 * q_val) * float(n_holes) / r_val
    m_spin = m_spin_eff - 7.0 * float(t_z_mu_b)
    denom_ratio = 9.0 * p_val - 6.0 * q_val
    ratio = (2.0 * q_val / denom_ratio) if abs(denom_ratio) > 1e-30 else 0.0

    return XMCDSumRuleResult(
        p=p_val,
        q=q_val,
        r=r_val,
        n_holes=float(n_holes),
        polarization_degree=float(polarization_degree),
        m_orb_mu_b=m_orb,
        m_spin_eff_mu_b=m_spin_eff,
        m_orb_over_m_spin=ratio,
        t_z_mu_b=float(t_z_mu_b),
        m_spin_mu_b=m_spin,
    )
