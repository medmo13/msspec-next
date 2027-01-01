"""Experimental benchmark validation for v0.0.31:
- Au(001) subsurface 4f7/2 and 4f5/2 SP-PED ([101] forward focusing at 45.0 deg)
- Pt(111) subsurface 4f7/2 and 4f5/2 SP-PED ([110] forward focusing at 35.3 deg)
- bcc Fe(001) L3 (2p3/2) & L2 (2p1/2) radial LSDA XMCD & sum rules (Chen et al., PRL 75, 152 (1995))
- Dirac solver scaling (MI vs Block-GMRES vs SE on Au(001), N = 9..38)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms

from msspec.cluster import Cluster
from msspec.config import (
    ExchangeCorrelation,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
    TMatrixConfig,
)
from msspec.ped import run_ped_dirac
from msspec.phagen import compute_dirac_potential_and_tmatrix
from msspec.xas import XASConfig, run_xmcd, xmcd_sum_rules


def _make_fcc_au_hemisphere(n_shells: int, a_fcc: float = 4.08) -> Cluster:
    """Build a C4v-symmetric fcc Au(001) hemisphere from complete radial shells."""
    shell_map: dict[float, list[list[float]]] = {}
    lim = max(2, n_shells)
    for ix in range(-lim, lim + 1):
        for iy in range(-lim, lim + 1):
            for iz in range(-lim, 1):
                base = [ix * a_fcc, iy * a_fcc, iz * a_fcc]
                for fx, fy, fz in (
                    (0.0, 0.0, 0.0),
                    (0.5, 0.5, 0.0),
                    (0.5, 0.0, 0.5),
                    (0.0, 0.5, 0.5),
                ):
                    p = [base[0] + fx * a_fcc, base[1] + fy * a_fcc, base[2] + fz * a_fcc]
                    if p[2] <= 1e-6:
                        r_key = round(float(np.linalg.norm(p)), 6)
                        shell_map.setdefault(r_key, []).append(p)
    radii = sorted(shell_map.keys())
    chosen: list[list[float]] = []
    for r_key in radii[:n_shells]:
        shell_pts = sorted(shell_map[r_key], key=lambda p: (-p[2], p[0], p[1]))
        chosen.extend(shell_pts)
    return Cluster(atoms=Atoms(symbols=["Au"] * len(chosen), positions=chosen), absorber=0)


def _make_fcc_au001_subsurface(n_shells: int = 4, a_fcc: float = 4.08) -> Cluster:
    """C4v-symmetric fcc Au(001) cluster with emitter in layer 2 (z_surf = +a/2).

    Nearest-neighbor [101] forward-focusing chains lie at theta = 45.0 deg, phi = 0 deg.
    """
    z_max = 0.5 * a_fcc
    shell_map: dict[float, list[list[float]]] = {}
    lim = max(2, n_shells)
    for ix in range(-lim, lim + 1):
        for iy in range(-lim, lim + 1):
            for iz in range(-lim, 2):
                base = [ix * a_fcc, iy * a_fcc, iz * a_fcc]
                for fx, fy, fz in (
                    (0.0, 0.0, 0.0),
                    (0.5, 0.5, 0.0),
                    (0.5, 0.0, 0.5),
                    (0.0, 0.5, 0.5),
                ):
                    p = [base[0] + fx * a_fcc, base[1] + fy * a_fcc, base[2] + fz * a_fcc]
                    if p[2] <= z_max + 1e-6:
                        r_key = round(float(np.linalg.norm(p)), 6)
                        shell_map.setdefault(r_key, []).append(p)
    radii = sorted(shell_map.keys())
    chosen: list[list[float]] = []
    for r_key in radii[:n_shells]:
        shell_pts = sorted(shell_map[r_key], key=lambda p: (abs(p[2]), -p[2], p[0], p[1]))
        chosen.extend(shell_pts)
    return Cluster(atoms=Atoms(symbols=["Au"] * len(chosen), positions=chosen), absorber=0)


def _make_fcc_pt111_subsurface(n_shells: int = 4, a_fcc: float = 3.924) -> Cluster:
    """C3v-symmetric fcc Pt(111) cluster with emitter in layer 2 (z_surf = +a/sqrt(3)).

    Right-handed frame: x = [11-2]/sqrt(6) (phi=0 deg), y = [-110]/sqrt(2), z = [111]/sqrt(3).
    Nearest-neighbor [110] forward-focusing chain lies at theta = 35.26 deg, phi = 0 deg.
    """
    ex = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)
    ey = np.array([-1.0, 1.0, 0.0]) / np.sqrt(2.0)
    ez = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    rot = np.vstack([ex, ey, ez])
    z_max = a_fcc / np.sqrt(3.0)

    shell_map: dict[float, list[list[float]]] = {}
    lim = max(2, n_shells)
    for ix in range(-lim, lim + 1):
        for iy in range(-lim, lim + 1):
            for iz in range(-lim, lim + 1):
                base = np.array([ix, iy, iz], dtype=np.float64) * a_fcc
                for fx, fy, fz in (
                    (0.0, 0.0, 0.0),
                    (0.5, 0.5, 0.0),
                    (0.5, 0.0, 0.5),
                    (0.0, 0.5, 0.5),
                ):
                    p_raw = base + np.array([fx, fy, fz]) * a_fcc
                    p_rot = rot @ p_raw
                    if p_rot[2] <= z_max + 1e-6:
                        r_key = round(float(np.linalg.norm(p_rot)), 6)
                        shell_map.setdefault(r_key, []).append(p_rot.tolist())
    radii = sorted(shell_map.keys())
    chosen: list[list[float]] = []
    for r_key in radii[:n_shells]:
        shell_pts = sorted(shell_map[r_key], key=lambda p: (abs(p[2]), -p[2], p[0], p[1]))
        chosen.extend(shell_pts)
    return Cluster(atoms=Atoms(symbols=["Pt"] * len(chosen), positions=chosen), absorber=0)


def _make_bcc_fe_cluster(a_bcc: float = 2.866) -> Cluster:
    """9-atom bcc Fe(001) cluster (central emitter + 8 nearest neighbors)."""
    h = 0.5 * a_bcc
    pos = [
        [0.0, 0.0, 0.0],
        [h, h, h],
        [h, h, -h],
        [h, -h, h],
        [h, -h, -h],
        [-h, h, h],
        [-h, h, -h],
        [-h, -h, h],
        [-h, -h, -h],
    ]
    return Cluster(atoms=Atoms(symbols=["Fe"] * 9, positions=pos), absorber=0)


def _run_fano_pair(
    cluster: Cluster,
    kinetic_energy_ev: float,
    lmax: int,
    thetas: np.ndarray,
    phis: np.ndarray,
    *,
    solver: SolverConfig | None = None,
) -> dict[str, object]:
    base_mt = MuffinTinConfig(relativistic_mode="dirac")
    base_tm = TMatrixConfig(lmax_mode="imposed", lmaxt=lmax)
    use_solver = (
        SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=8) if solver is None else solver
    )

    def _cfg(level: str, pol: Polarization) -> PEDConfig:
        return PEDConfig(
            level=level,
            kinetic_energy_ev=kinetic_energy_ev,
            muffin_tin=base_mt,
            source=SourceConfig(
                photon_energy_ev=1486.6, theta_deg=0.0, phi_deg=0.0, polarization=pol
            ),
            tmatrix=base_tm,
            solver=use_solver,
        )

    c72_l = _cfg("4f7/2", Polarization.CIRCULAR_LEFT)
    c72_r = _cfg("4f7/2", Polarization.CIRCULAR_RIGHT)
    c52_l = _cfg("4f5/2", Polarization.CIRCULAR_LEFT)
    c_ad, g_ad, dm72 = compute_dirac_potential_and_tmatrix(cluster, c72_l, lmaxt_override=lmax)
    c_ad52, g_ad52, dm52 = compute_dirac_potential_and_tmatrix(cluster, c52_l, lmaxt_override=lmax)

    r72_l = run_ped_dirac(c_ad, g_ad, dm72, c72_l, thetas, phis)
    r72_r = run_ped_dirac(c_ad, g_ad, dm72, c72_r, thetas, phis)
    r52_l = run_ped_dirac(c_ad52, g_ad52, dm52, c52_l, thetas, phis)
    assert r72_l.spin_polarization is not None
    assert r72_r.spin_polarization is not None
    assert r52_l.spin_polarization is not None

    pz_72_l = r72_l.spin_polarization[2]
    pz_72_r = r72_r.spin_polarization[2]
    pz_52_l = r52_l.spin_polarization[2]
    helicity_err = float(np.max(np.abs(pz_72_l + pz_72_r)))
    assert helicity_err < 1e-12, f"Helicity reversal symmetry violated: {helicity_err:.3e}"

    return {
        "r72_l": r72_l,
        "r52_l": r52_l,
        "pz_72_l": pz_72_l,
        "pz_72_r": pz_72_r,
        "pz_52_l": pz_52_l,
        "helicity_err": helicity_err,
        "fano_ratio_0": float(pz_72_l[0] / pz_52_l[0]) if abs(pz_52_l[0]) > 1e-12 else 0.0,
        "peak_theta_deg": float(thetas[int(np.argmax(r72_l.cross_section))]),
    }


def main() -> None:
    report_dir = Path(__file__).resolve().parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    thetas = np.linspace(0.0, 70.0, 71)
    phis = np.zeros_like(thetas)
    e_kin_au, lmax_au = 800.0, 10
    e_kin_pt, lmax_pt = 600.0, 9
    e_kin_sp, lmax_sp = 400.0, 5

    # 1. Subsurface Au(001) 4f ([101] forward focusing expected near 45.0 deg)
    clu_au = _make_fcc_au001_subsurface(n_shells=4)
    au_res = _run_fano_pair(clu_au, e_kin_au, lmax_au, thetas, phis)

    # 2. Subsurface Pt(111) 4f ([110] forward focusing expected near 35.26 deg)
    clu_pt = _make_fcc_pt111_subsurface(n_shells=4)
    pt_res = _run_fano_pair(clu_pt, e_kin_pt, lmax_pt, thetas, phis)

    # 3. Ferromagnetic bcc Fe(001) L3 (2p3/2) & L2 (2p1/2) near-edge radial LSDA XMCD + sum rules
    clu_fe = _make_bcc_fe_cluster()
    energies_fe = np.linspace(2.0, 22.0, 11)
    tm_fe_l3 = TMatrixConfig(
        exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_REAL,
        imaginary_part_ev=0.4,
        lmax_mode="imposed",
        lmaxt=3,
    )
    tm_fe_l2 = TMatrixConfig(
        exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_REAL,
        imaginary_part_ev=0.8,
        lmax_mode="imposed",
        lmaxt=3,
    )
    xmcd_l3_p = run_xmcd(
        clu_fe,
        XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(
                relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": 2.2}
            ),
            tmatrix=tm_fe_l3,
        ),
        energies_fe,
        lmaxt_override=3,
    )
    xmcd_l3_m = run_xmcd(
        clu_fe,
        XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(
                relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": -2.2}
            ),
            tmatrix=tm_fe_l3,
        ),
        energies_fe,
        lmaxt_override=3,
    )
    xmcd_l2_p = run_xmcd(
        clu_fe,
        XASConfig(
            level="2p1/2",
            muffin_tin=MuffinTinConfig(
                relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": 2.2}
            ),
            tmatrix=tm_fe_l2,
        ),
        energies_fe,
        lmaxt_override=3,
    )
    xmcd_flip_err = float(
        np.max(np.abs(xmcd_l3_p.xmcd + xmcd_l3_m.xmcd)) / np.max(np.abs(xmcd_l3_p.xas_avg))
    )
    assert xmcd_flip_err < 1e-12, f"XMCD flip antisymmetry violated: {xmcd_flip_err:.3e}"
    lsda_sr = xmcd_sum_rules(xmcd_l3_p, xmcd_l2_p, n_holes=3.39, step_edge_subtract=False)

    # 4. Dirac MI vs Block-GMRES vs SE scaling on Au(001) (N = 9, 14, 26, 34, 38)
    base_mt = MuffinTinConfig(relativistic_mode="dirac")
    base_tm = TMatrixConfig(lmax_mode="imposed", lmaxt=lmax_sp)
    cfg_scale_ref = PEDConfig(
        level="4f7/2",
        kinetic_energy_ev=e_kin_sp,
        muffin_tin=base_mt,
        source=SourceConfig(photon_energy_ev=1486.6, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=base_tm,
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    sizes: list[int] = []
    times_mi: list[float] = []
    times_gm: list[float] = []
    times_se: list[float] = []
    mem_mi_mb: list[float] = []
    mem_it_mb: list[float] = []
    th_s = np.array([0.0, 20.0, 45.0])
    ph_s = np.zeros(3)

    scale_clusters = [
        _make_fcc_au_hemisphere(2),
        _make_fcc_au_hemisphere(3),
        _make_fcc_au_hemisphere(4),
        _make_fcc_au_hemisphere(5),
        clu_au,
    ]
    for c_s in scale_clusters:
        n_at = len(c_s)
        sizes.append(n_at)
        c_sd, g_sd, dm_s = compute_dirac_potential_and_tmatrix(
            c_s, cfg_scale_ref, lmaxt_override=lmax_sp
        )
        n_d = n_at * 2 * (lmax_sp + 1) ** 2
        n_sc = n_at * (lmax_sp + 1) ** 2
        mem_mi_mb.append(float(n_d * n_d * 16 / (1024**2)))
        mem_it_mb.append(float(n_sc * n_sc * 16 / (1024**2)))

        for lst, solver in (
            (times_mi, SolverConfig(algorithm=MSAlgorithm.MI)),
            (
                times_gm,
                SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=30, gmres_tol=1e-10),
            ),
            (times_se, SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=12)),
        ):
            cfg_s = PEDConfig(
                level="4f7/2",
                kinetic_energy_ev=e_kin_sp,
                muffin_tin=base_mt,
                source=SourceConfig(
                    photon_energy_ev=1486.6, polarization=Polarization.CIRCULAR_LEFT
                ),
                tmatrix=base_tm,
                solver=solver,
            )
            t0 = time.perf_counter()
            run_ped_dirac(c_sd, g_sd, dm_s, cfg_s, th_s, ph_s)
            lst.append(float(time.perf_counter() - t0))

    summary = {
        "references": {
            "fano_4f": "U. Heinzmann and J. H. Dil, J. Phys.: Condens. Matter 24, 173001 (2012)",
            "fe_xmcd": "C. T. Chen et al., Phys. Rev. Lett. 75, 152 (1995)",
        },
        "au001_subsurface_4f": {
            "n_atoms": len(clu_au),
            "lmax": lmax_au,
            "kinetic_energy_ev": e_kin_au,
            "azimuth": "[100] (phi=0 deg)",
            "expected_ff_axis": "[101] at 45.00 deg",
            "peak_theta_4f72_deg": au_res["peak_theta_deg"],
            "pz_4f72_theta0": float(au_res["pz_72_l"][0]),  # type: ignore[index]
            "pz_4f52_theta0": float(au_res["pz_52_l"][0]),  # type: ignore[index]
            "fano_ratio_72_over_52_theta0": au_res["fano_ratio_0"],
            "canonical_atomic_fano_ratio": -0.75,
            "helicity_reversal_max_err": au_res["helicity_err"],
        },
        "pt111_subsurface_4f": {
            "n_atoms": len(clu_pt),
            "lmax": lmax_pt,
            "kinetic_energy_ev": e_kin_pt,
            "azimuth": "[11-2] (phi=0 deg)",
            "expected_ff_axis": "[110] at 35.26 deg",
            "peak_theta_4f72_deg": pt_res["peak_theta_deg"],
            "pz_4f72_theta0": float(pt_res["pz_72_l"][0]),  # type: ignore[index]
            "pz_4f52_theta0": float(pt_res["pz_52_l"][0]),  # type: ignore[index]
            "fano_ratio_72_over_52_theta0": pt_res["fano_ratio_0"],
            "canonical_atomic_fano_ratio": -0.75,
            "helicity_reversal_max_err": pt_res["helicity_err"],
        },
        "fe_l23_xmcd": {
            "n_atoms": 9,
            "lmax": 3,
            "mode": "radial_lsda",
            "mag_moment_mu_b": 2.2,
            "energies_ev": energies_fe.tolist(),
            "l3_xmcd": xmcd_l3_p.xmcd.tolist(),
            "l2_xmcd": xmcd_l2_p.xmcd.tolist(),
            "l3_max_asymmetry": float(np.max(np.abs(xmcd_l3_p.asymmetry))),
            "l2_max_asymmetry": float(np.max(np.abs(xmcd_l2_p.asymmetry))),
            "flip_antisymmetry_max_err": xmcd_flip_err,
            "lsda_sum_rules": {
                "p": lsda_sr.p,
                "q": lsda_sr.q,
                "r": lsda_sr.r,
                "n_holes": lsda_sr.n_holes,
                "m_orb_mu_b": lsda_sr.m_orb_mu_b,
                "m_spin_eff_mu_b": lsda_sr.m_spin_eff_mu_b,
                "m_orb_over_m_spin": lsda_sr.m_orb_over_m_spin,
            },
            "chen1995_reference": {
                "l3_edge_ev": 706.8,
                "l2_edge_ev": 719.9,
                "m_spin_mu_b": 1.98,
                "m_orb_mu_b": 0.085,
                "m_orb_over_m_spin": 0.043,
                "n_holes_3d": 3.39,
            },
        },
        "dirac_solver_scaling": {
            "n_atoms": sizes,
            "lmax": lmax_sp,
            "wall_s_mi": times_mi,
            "wall_s_gmres": times_gm,
            "wall_s_se": times_se,
            "matrix_mb_mi": mem_mi_mb,
            "matrix_mb_gsc": mem_it_mb,
        },
    }
    json_path = report_dir / "v0.0.30_dirac_validation.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # 4-panel publication-grade figure
    plt.rcParams.update({"font.size": 9.5, "axes.linewidth": 0.9})
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.8))

    # (a) Au(001) subsurface 4f polar diffraction
    ax = axes[0, 0]
    i_au_72 = au_res["r72_l"].cross_section  # type: ignore[attr-defined]
    i_au_52 = au_res["r52_l"].cross_section  # type: ignore[attr-defined]
    ax.plot(
        thetas, i_au_72 / float(np.mean(i_au_72)), color="#1f4e79", lw=1.8, label=r"Au $4f_{7/2}$"
    )
    ax.plot(
        thetas,
        i_au_52 / float(np.mean(i_au_52)),
        color="#c0392b",
        lw=1.5,
        ls="--",
        label=r"Au $4f_{5/2}$",
    )
    ax.axvline(45.0, color="#555555", lw=1.0, ls=":", label=r"[101] $45.0^\circ$")
    ax.set_xlabel(r"Polar angle $\theta$ ($^\circ$)")
    ax.set_ylabel("Normalized intensity (a.u.)")
    ax.set_title(r"(a) Au(001) 4f diffraction ($\phi = 0^\circ$, $E_k = 800$ eV)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25, lw=0.6)

    # (b) Pt(111) subsurface 4f diffraction & Fano spin polarization
    ax = axes[0, 1]
    i_pt_72 = pt_res["r72_l"].cross_section  # type: ignore[attr-defined]
    ax.plot(
        thetas,
        i_pt_72 / float(np.mean(i_pt_72)),
        color="#2c3e50",
        lw=1.8,
        label=r"Pt $4f_{7/2}$ $I(\theta)$",
    )
    ax.axvline(35.26, color="#555555", lw=1.0, ls=":", label=r"[110] $35.3^\circ$")
    ax.set_xlabel(r"Polar angle $\theta$ ($^\circ$)")
    ax.set_ylabel("Normalized intensity (a.u.)")
    ax2 = ax.twinx()
    ax2.plot(
        thetas,
        pt_res["pz_72_l"],
        color="#1f4e79",
        lw=1.4,
        ls="-.",
        label=r"$4f_{7/2}\ P_z\ (\sigma^+)$",
    )
    ax2.plot(
        thetas,
        pt_res["pz_52_l"],
        color="#c0392b",
        lw=1.3,
        ls="--",
        label=r"$4f_{5/2}\ P_z\ (\sigma^+)$",
    )
    ax2.axhline(0.0, color="k", lw=0.5, alpha=0.4)
    ax2.set_ylabel(r"Spin polarization $P_z$")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.8, loc="upper right")
    ax.set_title(r"(b) Pt(111) 4f diffraction & Fano $P_z$ ($E_k = 600$ eV)")
    ax.grid(alpha=0.25, lw=0.6)

    # (c) bcc Fe(001) L3 and L2 XMCD
    ax = axes[1, 0]
    ax.plot(
        energies_fe,
        xmcd_l3_p.xmcd * 1e3,
        "o-",
        color="#1f4e79",
        lw=1.7,
        ms=4,
        label=r"$L_3\ (2p_{3/2}),\ +m$",
    )
    ax.plot(
        energies_fe,
        xmcd_l3_m.xmcd * 1e3,
        "s:",
        color="#5b9bd5",
        lw=1.3,
        ms=3.5,
        label=r"$L_3\ (2p_{3/2}),\ -m$",
    )
    ax.plot(
        energies_fe,
        xmcd_l2_p.xmcd * 1e3,
        "^--",
        color="#c0392b",
        lw=1.7,
        ms=4,
        label=r"$L_2\ (2p_{1/2}),\ +m$",
    )
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xlabel("Kinetic energy (eV)")
    ax.set_ylabel(r"XMCD ($\times 10^{-3}$ a.u.)")
    ax.set_title(r"(c) bcc Fe(001) $L_{2,3}$ radial LSDA XMCD ($2.2\,\mu_B$)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25, lw=0.6)

    # (d) Dirac solver scaling (memory & wall time)
    ax = axes[1, 1]
    ax.plot(sizes, times_mi, "o-", color="#2c3e50", lw=1.8, ms=5, label="Dirac MI (LU)")
    ax.plot(sizes, times_gm, "s--", color="#1f77b4", lw=1.7, ms=5, label="Dirac Block-GMRES(30)")
    ax.plot(sizes, times_se, "^:", color="#d95f02", lw=1.7, ms=5, label="Dirac SE ($n=12$)")
    ax.set_xlabel(r"Cluster size $N$ (Au atoms, $\ell_{\max} = 5$)")
    ax.set_ylabel("Wall time (s)")
    ax.set_xticks(sizes)
    ax.set_title("(d) Dirac solver scaling (Au(001))")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25, lw=0.6)

    fig.tight_layout(pad=1.5)
    fig_path = report_dir / "v0.0.30_dirac_validation.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    print(f"Saved {json_path} and {fig_path}")


if __name__ == "__main__":
    main()
