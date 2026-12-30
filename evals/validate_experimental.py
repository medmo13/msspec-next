"""Experimental validation of msspec-next (pure F2008+ phagen + RA/MI).

Datasets (read-only):
  1. Ag(001) Ag 3d5/2 2D XPD (KE = 1118.70 eV, hv = 1486.6 eV)
     Liang et al., J. Appl. Cryst. 51, 935 (2018), DOI: 10.1107/S1600576718004314.
  2. Sb/Ag(111) Sb 4d LEPD (hv = 80, 90 eV; theta = 40 deg azimuthal scans)
     Cruguel, Natoli et al., Phys. Rev. B 55, R16061 (1997), DOI: 10.1103/PhysRevB.55.R16061.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111
from scipy.integrate import quad
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from msspec.cluster import Cluster  # noqa: E402
from msspec.config import (  # noqa: E402
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
    TMatrixConfig,
)
from msspec.ped import run_ped_from_atoms, scan_phi  # noqa: E402

EXP_AG001_NPZ = Path(
    "/home/mohammed/Desktop/REAL-WORK/Conv_EYE/results/exp_ag001/exp_ag001_processed.npz"
)
EXP_SBAG111_CSV = Path(
    "/home/mohammed/Desktop/REAL-WORK/Conv_EYE/results/exp_sbag111/exp_cruguel1997_digitized.csv"
)
REPORT_DIR = Path(__file__).resolve().parent / "reports"


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _debye_msd_ang2(mass_u: float, temp_k: float, theta_d_k: float) -> float:
    """Isotropic 1D mean-square displacement <u^2> in A^2 from the Debye model."""
    hbar = 1.054571817e-34
    kb = 1.380649e-23
    amu = 1.66053906660e-27
    x_max = theta_d_k / temp_k
    val, _ = quad(lambda x: x / (math.exp(x) - 1.0) if x > 1e-6 else 1.0, 0.0, x_max)
    phi_1 = (1.0 / x_max) * val
    u2_m2 = (3.0 * hbar * hbar) / (mass_u * amu * kb * theta_d_k) * (0.25 + phi_1 / x_max)
    # 1D projection <u_1D^2> = <u^2> / 3 in A^2 (matching MsSpec uj2)
    return float((u2_m2 / 3.0) * 1.0e20)


def _norm01(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(arr)), float(np.max(arr))
    return (arr - lo) / max(hi - lo, 1e-30)


def _ra_and_r(sim: np.ndarray, exp: np.ndarray) -> tuple[float, float]:
    """Raw linear reliability factor R_a and Pearson r (no nonlinear tone-mapping)."""
    ra = float(np.sum((sim - exp) ** 2) / max(np.sum(sim**2 + exp**2), 1e-30))
    r = float(np.corrcoef(sim, exp)[0, 1]) if np.std(sim) > 0.0 and np.std(exp) > 0.0 else 0.0
    return ra, r


def _build_ag001_cluster(radius_ang: float, plane_idx: int, uj2: float) -> Cluster:
    a = 4.0853
    cell = bulk("Ag", crystalstructure="fcc", a=a, cubic=True)
    reach = radius_ang + 4.0 * a + 3.0
    reps = int(math.ceil(2.0 * reach / a)) + 1
    block = cell.repeat((reps, reps, reps))
    block.positions -= block.positions.mean(axis=0)
    z = block.positions[:, 2]
    window = np.hypot(block.positions[:, 0], block.positions[:, 1]) < reach * 0.5
    levels = np.unique(np.round(z[window & (np.abs(z) < max(4.0 * a, radius_ang + 2.0 * a))], 3))[
        ::-1
    ]
    surface = levels[int(np.argmin(np.abs(levels)))]
    below = [lv for lv in levels if lv <= surface + 1e-6]
    emitter_level = below[plane_idx]
    cands = np.where(np.abs(z - emitter_level) < 0.02)[0]
    emitter_idx = int(
        cands[int(np.argmin(np.hypot(block.positions[cands, 0], block.positions[cands, 1])))]
    )
    block.positions -= block.positions[emitter_idx]
    r = np.linalg.norm(block.positions, axis=1)
    keep = (r <= radius_ang) & (block.positions[:, 2] <= (surface - emitter_level) + 0.02)
    cl = block[keep].copy()
    abs_idx = int(np.where(np.linalg.norm(cl.positions, axis=1) < 1e-6)[0][0])
    cl.set_pbc(False)
    return Cluster(
        atoms=cl,
        absorber=abs_idx,
        mean_square_vibration=np.full(len(cl), uj2, dtype=np.float64),
    )


def _fold_c4v(cs_q: np.ndarray) -> np.ndarray:
    """Fold [0, 90] deg (dphi=2 deg, 46 cols) by C4v onto [0, 360] deg (181 cols)."""
    n_th = cs_q.shape[0]
    out = np.empty((n_th, 181), dtype=np.float64)
    # Mirror-symmetrize quadrant across 45 deg
    q = 0.5 * (cs_q + cs_q[:, ::-1])
    out[:, 0:46] = q
    out[:, 45:91] = q[:, ::-1]
    out[:, 90:136] = q
    out[:, 135:181] = q[:, ::-1]
    return out


def _validate_ag001() -> tuple[dict[str, object], dict[str, np.ndarray]]:
    data = np.load(EXP_AG001_NPZ, allow_pickle=False)
    th_exp = np.asarray(data["theta"], dtype=np.float64)
    ph_exp = np.asarray(data["phi"], dtype=np.float64)
    chi_exp = np.asarray(data["chi_exp"], dtype=np.float64)

    uj2_ag = _debye_msd_ang2(mass_u=107.8682, temp_k=300.0, theta_d_k=225.0)
    th_grid = np.linspace(0.0, 72.0, 37)
    ph_q = np.linspace(0.0, 90.0, 46)
    ph_full = np.linspace(0.0, 360.0, 181)
    th_mesh, ph_mesh = np.meshgrid(th_grid, ph_q, indexing="ij")
    th_flat = th_mesh.ravel()
    ph_flat = ph_mesh.ravel()

    cfg = PEDConfig(
        level="3d",
        kinetic_energy_ev=1118.70,
        tmatrix=TMatrixConfig(lmax_mode="max_ke", lmaxt=24),
        source=SourceConfig(
            photon_energy_ev=1486.6,
            theta_deg=-55.0,
            phi_deg=0.0,
            polarization=Polarization.UNPOLARIZED,
        ),
        solver=SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=1, ra_cutoff=2),
    )

    cs_sum_q = np.zeros((37, 46), dtype=np.float64)
    plane_counts: list[int] = []
    for p_idx in range(4):
        clu = _build_ag001_cluster(radius_ang=5.5, plane_idx=p_idx, uj2=uj2_ag)
        plane_counts.append(len(clu))
        res = run_ped_from_atoms(clu, cfg, th_flat, ph_flat)
        cs_sum_q += res.cross_section.reshape(37, 46)

    cs_2d = _fold_c4v(cs_sum_q)
    # Gaussian angular broadening (sigma = 2.5 deg, wrap azimuth)
    cs_sm = gaussian_filter(cs_2d, sigma=(2.5 / 2.0, 2.5 / 2.0), mode=("reflect", "wrap"))
    mean_ring = np.trapezoid(cs_sm[:, :-1], ph_full[:-1], axis=1) / 360.0
    chi_2d = (cs_sm - mean_ring[:, None]) / np.maximum(mean_ring[:, None], 1e-12)

    interp = RegularGridInterpolator((th_grid, ph_full), chi_2d, bounds_error=False, fill_value=0.0)
    mask = (th_exp >= 6.0) & (th_exp <= 68.0)
    # Fit azimuth offset phi_0 around known Ag(001) crystal alignment (~37.8 deg)
    best_r = -2.0
    best_ra = 99.0
    best_phi0 = 0.0
    for phi0 in np.linspace(0.0, 90.0, 181):
        pts = np.column_stack([th_exp[mask], (ph_exp[mask] - phi0) % 360.0])
        chi_s = interp(pts)
        ra, r = _ra_and_r(chi_s, chi_exp[mask])
        if r > best_r:
            best_r, best_ra, best_phi0 = r, ra, float(phi0)

    pts_best = np.column_stack([th_exp[mask], (ph_exp[mask] - best_phi0) % 360.0])
    chi_sim_pts = interp(pts_best)
    metrics: dict[str, object] = {
        "dataset": "Ag(001) Ag 3d5/2 2D XPD (Liang et al., J. Appl. Cryst. 51, 935, 2018)",
        "source_file": str(EXP_AG001_NPZ),
        "source_sha256_prefix": _sha256_prefix(EXP_AG001_NPZ),
        "n_exp_pixels": int(np.sum(mask)),
        "radius_ang": 5.5,
        "planes": [0, 1, 2, 3],
        "plane_atom_counts": plane_counts,
        "solver": "SE + Rehr-Albers (order=1, ra_cutoff=2, lmax_mode=max_ke, lmaxt=24)",
        "uj2_ang2": uj2_ag,
        "sigma_deg": 2.5,
        "phi0_deg": best_phi0,
        "R_a": best_ra,
        "pearson_r": best_r,
    }
    arrays = {
        "th_exp": th_exp[mask],
        "ph_exp": ph_exp[mask],
        "chi_exp": chi_exp[mask],
        "chi_sim": chi_sim_pts,
        "th_grid": th_grid,
        "ph_full": ph_full,
        "chi_2d": chi_2d,
        "phi0_deg": np.array([best_phi0]),
    }
    return metrics, arrays


def _build_sbag111_cluster(radius_ang: float = 7.5, a: float = 4.0853) -> Cluster:
    slab = fcc111("Ag", size=(15, 15, 7), a=a)
    pos = slab.get_positions()
    ztop = pos[:, 2].max()
    cands = np.where(np.abs(pos[:, 2] - ztop) < 0.05)[0]
    cx, cy = pos[:, 0].mean(), pos[:, 1].mean()
    ei = int(cands[int(np.argmin(np.hypot(pos[cands, 0] - cx, pos[cands, 1] - cy)))])
    rel = pos - pos[ei]

    # Align +x (phi=0) directly over a nearest 2nd-layer Ag atom (Fig. 3, Cruguel et al. 1997)
    l2 = np.where((rel[:, 2] < -1.5) & (rel[:, 2] > -3.0))[0]
    j0 = int(l2[int(np.argmin(np.hypot(rel[l2, 0], rel[l2, 1])))])
    ang = math.atan2(rel[j0, 1], rel[j0, 0])
    ca, sa = math.cos(-ang), math.sin(-ang)
    rot = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    rel = rel @ rot.T

    keep = np.linalg.norm(rel, axis=1) <= radius_ang
    s_pos = rel[keep].copy()
    ai = int(np.argmin(np.linalg.norm(s_pos, axis=1)))
    s_pos -= s_pos[ai]
    syms = ["Ag"] * len(s_pos)
    syms[ai] = "Sb"
    return Cluster(
        atoms=Atoms(symbols=syms, positions=s_pos),
        absorber=ai,
        mean_square_vibration=np.zeros(len(syms), dtype=np.float64),
    )


def _fold_c3v(cs_half: np.ndarray) -> np.ndarray:
    """Extend 120-deg periodic scan on [0, 120] onto [-120, 120] (81 points)."""
    left = 0.5 * (cs_half + cs_half[::-1])
    out = np.empty(81, dtype=np.float64)
    out[:41] = left
    out[40:] = left
    return out


def _validate_sbag111() -> tuple[dict[str, object], dict[str, np.ndarray]]:
    rows = list(csv.DictReader(EXP_SBAG111_CSV.open(encoding="utf-8")))
    phi_exp = np.array([float(r["phi_deg"]) for r in rows], dtype=np.float64)
    i80_exp = np.array([float(r["I_80eV"]) for r in rows], dtype=np.float64)
    i90_exp = np.array([float(r["I_90eV"]) for r in rows], dtype=np.float64)

    clu = _build_sbag111_cluster(radius_ang=7.5)
    phi_half = np.linspace(0.0, 120.0, 41)
    results: dict[str, object] = {}
    arrays: dict[str, np.ndarray] = {
        "phi": phi_exp,
        "i80_exp": i80_exp,
        "i90_exp": i90_exp,
        "pos": clu.atoms.positions.copy(),
        "nums": clu.atoms.numbers.copy(),
    }

    for hv, ke, exp_curve, key in (
        (80.0, 47.0, i80_exp, "hv80"),
        (90.0, 57.0, i90_exp, "hv90"),
    ):
        cfg = PEDConfig(
            level="4d",
            kinetic_energy_ev=ke,
            muffin_tin=MuffinTinConfig(interstitial_potential_ev=10.0),
            tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=8),
            source=SourceConfig(
                photon_energy_ev=hv,
                theta_deg=45.0,
                phi_deg=0.0,
                polarization=Polarization.LINEAR_QOZ,
            ),
            solver=SolverConfig(algorithm=MSAlgorithm.MI),
        )
        res = scan_phi(clu, cfg, theta_deg=40.0, phi_deg=phi_half, lmaxt_override=8)
        sim_full = _fold_c3v(res.cross_section)
        ra, r = _ra_and_r(_norm01(sim_full), _norm01(exp_curve))
        results[key] = {
            "hv_ev": hv,
            "ke_ev": ke,
            "vint_ev": 10.0,
            "R_a": ra,
            "pearson_r": r,
        }
        arrays[f"{key}_sim"] = _norm01(sim_full)

    metrics: dict[str, object] = {
        "dataset": "Sb/Ag(111) Sb 4d LEPD (Cruguel, Natoli et al., PRB 55, R16061, 1997)",
        "source_file": str(EXP_SBAG111_CSV),
        "source_sha256_prefix": _sha256_prefix(EXP_SBAG111_CSV),
        "n_atoms": len(clu),
        "radius_ang": 7.5,
        "theta_deg": 40.0,
        "solver": "MI (lmaxt=8, linear_qOz, theta_light=45 deg)",
        "scans": results,
    }
    return metrics, arrays


def _plot_validation(
    ag_m: dict[str, object],
    ag_a: dict[str, np.ndarray],
    sb_m: dict[str, object],
    sb_a: dict[str, np.ndarray],
    out_png: Path,
) -> None:
    fig = plt.figure(figsize=(12.0, 7.6), dpi=180)
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.48)

    # Row 1: Ag(001) stereographic Experiment, msspec-next (RA), and azimuthal cut at theta=44 deg
    vmax = float(np.percentile(np.abs(ag_a["chi_exp"]), 98))
    ax1 = fig.add_subplot(gs[0, 0], projection="polar")
    sc1 = ax1.scatter(
        np.deg2rad(ag_a["ph_exp"]),
        ag_a["th_exp"],
        c=ag_a["chi_exp"],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        s=10,
    )
    ax1.set_title("(a) Ag(001) Experiment", fontsize=10, pad=10)
    ax1.set_ylim(0, 70)
    ax1.set_yticklabels([])
    fig.colorbar(sc1, ax=ax1, fraction=0.046, pad=0.08, label=r"$\chi$")

    ax2 = fig.add_subplot(gs[0, 1], projection="polar")
    sc2 = ax2.scatter(
        np.deg2rad(ag_a["ph_exp"]),
        ag_a["th_exp"],
        c=ag_a["chi_sim"],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        s=10,
    )
    ax2.set_title(
        f"(b) Rehr–Albers (R_a={ag_m['R_a']:.3f}, r={ag_m['pearson_r']:.3f})",
        fontsize=10,
        pad=10,
    )
    ax2.set_ylim(0, 70)
    ax2.set_yticklabels([])
    fig.colorbar(sc2, ax=ax2, fraction=0.046, pad=0.08, label=r"$\chi$")

    ax3 = fig.add_subplot(gs[0, 2])
    ring_mask = np.abs(ag_a["th_exp"] - 44.0) < 0.5
    order = np.argsort(ag_a["ph_exp"][ring_mask])
    ax3.plot(
        ag_a["ph_exp"][ring_mask][order],
        ag_a["chi_exp"][ring_mask][order],
        "o",
        ms=3.5,
        color="#222222",
        label="Exp.",
    )
    ax3.plot(
        ag_a["ph_exp"][ring_mask][order],
        ag_a["chi_sim"][ring_mask][order],
        "-",
        lw=1.8,
        color="#1f77b4",
        label="RA (order=1)",
    )
    ax3.set_title(r"(c) Ag(001) cut at $\theta = 44^\circ$", fontsize=10)
    ax3.set_xlabel(r"$\phi$ (deg)")
    ax3.set_ylabel(r"Anisotropy $\chi$")
    ax3.legend(frameon=False, fontsize=8)
    ax3.grid(alpha=0.25)

    # Row 2: Sb/Ag(111) 80 eV, 90 eV, and cluster top view
    scans = sb_m["scans"]
    assert isinstance(scans, dict)
    for col, (key, title_ev, exp_k) in enumerate(
        (("hv80", "80 eV", "i80_exp"), ("hv90", "90 eV", "i90_exp"))
    ):
        ax = fig.add_subplot(gs[1, col])
        sc_m = scans[key]
        ax.plot(sb_a["phi"], sb_a[exp_k], "o", ms=3.0, color="#222222", label="Exp.")
        ax.plot(sb_a["phi"], sb_a[f"{key}_sim"], "-", lw=1.8, color="#d62728", label="MI")
        ax.set_title(
            f"({chr(ord('d') + col)}) Sb/Ag(111) {title_ev} "
            f"(R_a={sc_m['R_a']:.3f}, r={sc_m['pearson_r']:.3f})",
            fontsize=10,
        )
        ax.set_xlabel(r"$\phi$ (deg)")
        ax.set_ylabel("Normalized intensity")
        ax.set_xlim(-120, 120)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.25)

    axc = fig.add_subplot(gs[1, 2])
    pos = sb_a["pos"]
    nums = sb_a["nums"]
    sub_mask = (nums == 47) & (pos[:, 2] < -0.5)
    top_mask = (nums == 47) & (pos[:, 2] >= -0.5)
    sb_mask = nums == 51
    axc.scatter(pos[sub_mask, 0], pos[sub_mask, 1], s=48, c="#9ecae1", label="Ag subsurface")
    axc.scatter(pos[top_mask, 0], pos[top_mask, 1], s=64, c="#2171b5", label="Ag top layer")
    axc.scatter(pos[sb_mask, 0], pos[sb_mask, 1], s=110, c="#d62728", zorder=5, label="Sb emitter")
    axc.set_aspect("equal")
    axc.set_title(f"(f) Sb/Ag(111) cluster (N={len(nums)})", fontsize=10)
    axc.set_xlabel(r"$x$ ($\mathrm{\AA}$)")
    axc.set_ylabel(r"$y$ ($\mathrm{\AA}$)")
    axc.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    axc.grid(alpha=0.2)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ag_m, ag_a = _validate_ag001()
    sb_m, sb_a = _validate_sbag111()
    out_json = REPORT_DIR / "v0.0.12_experimental.json"
    out_png = REPORT_DIR / "v0.0.12_experimental_validation.png"
    out_json.write_text(
        json.dumps({"ag001": ag_m, "sbag111": sb_m}, indent=2) + "\n",
        encoding="utf-8",
    )
    _plot_validation(ag_m, ag_a, sb_m, sb_a, out_png)
    print(
        f"Ag(001) 2D XPD: R_a={ag_m['R_a']:.4f}, r={ag_m['pearson_r']:.4f}, "
        f"phi0={ag_m['phi0_deg']:.2f}"
    )
    scans = sb_m["scans"]
    assert isinstance(scans, dict)
    for k in ("hv80", "hv90"):
        s = scans[k]
        print(f"Sb/Ag(111) {k}: R_a={s['R_a']:.4f}, r={s['pearson_r']:.4f}")
    print(f"Saved {out_json} and {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
