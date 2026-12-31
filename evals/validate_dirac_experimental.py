"""Phase 3 relativistic validation: Au(001) 4f SP-PED, Fe(001) L2,3 XMCD & solver scaling."""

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
from msspec.xas import XASConfig, run_xmcd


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


def main() -> None:
    report_dir = Path(__file__).resolve().parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Au(001) 4f7/2 and 4f5/2 SP-PED (4 complete C4v shells -> N = 26, E_kin = 400 eV, lmax = 5)
    clu_au = _make_fcc_au_hemisphere(4)
    n_au_sp = len(clu_au)
    thetas = np.linspace(0.0, 70.0, 36)
    phis = np.zeros_like(thetas)
    base_mt = MuffinTinConfig(relativistic_mode="dirac")
    base_tm = TMatrixConfig(lmax_mode="imposed", lmaxt=5)
    gm_solver = SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=30, gmres_tol=1e-10)

    cfg_72_l = PEDConfig(
        level="4f7/2",
        kinetic_energy_ev=400.0,
        muffin_tin=base_mt,
        source=SourceConfig(
            photon_energy_ev=1486.6,
            theta_deg=0.0,
            phi_deg=0.0,
            polarization=Polarization.CIRCULAR_LEFT,
        ),
        tmatrix=base_tm,
        solver=gm_solver,
    )
    cfg_72_r = PEDConfig(
        level="4f7/2",
        kinetic_energy_ev=400.0,
        muffin_tin=base_mt,
        source=SourceConfig(
            photon_energy_ev=1486.6,
            theta_deg=0.0,
            phi_deg=0.0,
            polarization=Polarization.CIRCULAR_RIGHT,
        ),
        tmatrix=base_tm,
        solver=gm_solver,
    )
    cfg_52_l = PEDConfig(
        level="4f5/2",
        kinetic_energy_ev=400.0,
        muffin_tin=base_mt,
        source=SourceConfig(
            photon_energy_ev=1486.6,
            theta_deg=0.0,
            phi_deg=0.0,
            polarization=Polarization.CIRCULAR_LEFT,
        ),
        tmatrix=base_tm,
        solver=gm_solver,
    )
    clu_ad, grp_ad, dmat_au = compute_dirac_potential_and_tmatrix(
        clu_au, cfg_72_l, lmaxt_override=5
    )
    res_72_l = run_ped_dirac(clu_ad, grp_ad, dmat_au, cfg_72_l, thetas, phis)
    res_72_r = run_ped_dirac(clu_ad, grp_ad, dmat_au, cfg_72_r, thetas, phis)
    res_52_l = run_ped_dirac(clu_ad, grp_ad, dmat_au, cfg_52_l, thetas, phis)
    assert res_72_l.spin_polarization is not None
    assert res_72_r.spin_polarization is not None
    assert res_52_l.spin_polarization is not None

    pz_72_l = res_72_l.spin_polarization[2]
    pz_72_r = res_72_r.spin_polarization[2]
    pz_52_l = res_52_l.spin_polarization[2]
    fano_ratio_0 = float(pz_72_l[0] / pz_52_l[0]) if abs(pz_52_l[0]) > 1e-12 else 0.0
    helicity_err = float(np.max(np.abs(pz_72_l + pz_72_r)))
    assert helicity_err < 1e-12, f"Helicity reversal symmetry violated: {helicity_err:.3e}"

    # 2. Ferromagnetic bcc Fe(001) L3 (2p3/2) & L2 (2p1/2) XMCD (B_xc = 1.5 eV)
    clu_fe = _make_bcc_fe_cluster()
    energies_fe = np.linspace(40.0, 140.0, 11)
    tm_fe = TMatrixConfig(lmax_mode="imposed", lmaxt=3)
    xmcd_l3_p = run_xmcd(
        clu_fe,
        XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac", b_xc_ev={"Fe": 1.5}),
            tmatrix=tm_fe,
        ),
        energies_fe,
        lmaxt_override=3,
    )
    xmcd_l3_m = run_xmcd(
        clu_fe,
        XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac", b_xc_ev={"Fe": -1.5}),
            tmatrix=tm_fe,
        ),
        energies_fe,
        lmaxt_override=3,
    )
    xmcd_l2_p = run_xmcd(
        clu_fe,
        XASConfig(
            level="2p1/2",
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac", b_xc_ev={"Fe": 1.5}),
            tmatrix=tm_fe,
        ),
        energies_fe,
        lmaxt_override=3,
    )
    xmcd_flip_err = float(
        np.max(np.abs(xmcd_l3_p.xmcd + xmcd_l3_m.xmcd)) / np.max(np.abs(xmcd_l3_p.xas_avg))
    )
    assert xmcd_flip_err < 1e-12, f"XMCD flip antisymmetry violated: {xmcd_flip_err:.3e}"

    # 3. Dirac MI vs GMRES vs SE scaling on complete Au(001) shells (N = 9, 14, 26, lmax = 5)
    shell_counts = [2, 3, 4]
    sizes: list[int] = []
    times_mi: list[float] = []
    times_gm: list[float] = []
    times_se: list[float] = []
    mem_mi_mb: list[float] = []
    mem_it_mb: list[float] = []
    th_s = np.array([0.0, 20.0, 45.0])
    ph_s = np.zeros(3)

    for n_sh in shell_counts:
        c_s = _make_fcc_au_hemisphere(n_sh)
        n_at = len(c_s)
        sizes.append(n_at)
        c_sd, g_sd, dm_s = compute_dirac_potential_and_tmatrix(c_s, cfg_72_l, lmaxt_override=5)
        n_d = n_at * 2 * (5 + 1) ** 2
        n_sc = n_at * (5 + 1) ** 2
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
                kinetic_energy_ev=400.0,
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
        "au_4f_sp_ped": {
            "n_atoms": n_au_sp,
            "lmax": 5,
            "kinetic_energy_ev": 400.0,
            "pz_4f72_theta0": float(pz_72_l[0]),
            "pz_4f52_theta0": float(pz_52_l[0]),
            "fano_ratio_72_over_52_theta0": fano_ratio_0,
            "canonical_atomic_fano_ratio": -0.75,
            "helicity_reversal_max_err": helicity_err,
            "peak_theta_4f72_deg": float(thetas[int(np.argmax(res_72_l.cross_section))]),
        },
        "fe_l23_xmcd": {
            "n_atoms": 9,
            "lmax": 3,
            "b_xc_ev": 1.5,
            "energies_ev": energies_fe.tolist(),
            "l3_xmcd": xmcd_l3_p.xmcd.tolist(),
            "l2_xmcd": xmcd_l2_p.xmcd.tolist(),
            "l3_max_asymmetry": float(np.max(np.abs(xmcd_l3_p.asymmetry))),
            "l2_max_asymmetry": float(np.max(np.abs(xmcd_l2_p.asymmetry))),
            "flip_antisymmetry_max_err": xmcd_flip_err,
        },
        "dirac_solver_scaling": {
            "n_atoms": sizes,
            "lmax": 5,
            "wall_s_mi": times_mi,
            "wall_s_gmres": times_gm,
            "wall_s_se": times_se,
            "matrix_mb_mi": mem_mi_mb,
            "matrix_mb_gsc": mem_it_mb,
        },
    }
    json_path = report_dir / "v0.0.19_dirac_validation.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # 4-panel publication-grade figure (clean labels, zero workflow jargon)
    plt.rcParams.update({"font.size": 9.5, "axes.linewidth": 0.9})
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.6))

    # (a) Au(001) 4f7/2 and 4f5/2 polar intensity
    ax = axes[0, 0]
    i72 = res_72_l.cross_section / float(np.mean(res_72_l.cross_section))
    i52 = res_52_l.cross_section / float(np.mean(res_52_l.cross_section))
    ax.plot(thetas, i72, color="#1f4e79", lw=1.8, label=r"$\mathrm{Au}\ 4f_{7/2}$")
    ax.plot(thetas, i52, color="#c0392b", lw=1.5, ls="--", label=r"$\mathrm{Au}\ 4f_{5/2}$")
    ax.set_xlabel(r"Polar angle $\theta$ ($^\circ$)")
    ax.set_ylabel("Normalized intensity (a.u.)")
    ax.set_title("(a) Au(001) 4f polar diffraction ($E_k = 400$ eV)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, lw=0.6)

    # (b) Au(001) 4f Fano spin polarization P_z(theta)
    ax = axes[0, 1]
    ax.plot(thetas, pz_72_l, color="#1f4e79", lw=1.8, label=r"$4f_{7/2}$, $\sigma^+$")
    ax.plot(thetas, pz_72_r, color="#1f4e79", lw=1.3, ls=":", label=r"$4f_{7/2}$, $\sigma^-$")
    ax.plot(thetas, pz_52_l, color="#c0392b", lw=1.6, ls="--", label=r"$4f_{5/2}$, $\sigma^+$")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xlabel(r"Polar angle $\theta$ ($^\circ$)")
    ax.set_ylabel(r"Spin polarization $P_z$")
    ax.set_title(r"(b) Au(001) 4f Fano spin polarization")
    ax.legend(frameon=False, ncol=1, loc="best")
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
        label=r"$L_3\ (2p_{3/2}),\ +B_{\mathrm{xc}}$",
    )
    ax.plot(
        energies_fe,
        xmcd_l3_m.xmcd * 1e3,
        "s:",
        color="#5b9bd5",
        lw=1.3,
        ms=3.5,
        label=r"$L_3\ (2p_{3/2}),\ -B_{\mathrm{xc}}$",
    )
    ax.plot(
        energies_fe,
        xmcd_l2_p.xmcd * 1e3,
        "^--",
        color="#c0392b",
        lw=1.7,
        ms=4,
        label=r"$L_2\ (2p_{1/2}),\ +B_{\mathrm{xc}}$",
    )
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xlabel("Kinetic energy (eV)")
    ax.set_ylabel(r"XMCD ($\times 10^{-3}$ a.u.)")
    ax.set_title(r"(c) bcc Fe(001) $L_{2,3}$ XMCD ($B_{\mathrm{xc}} = 1.5$ eV)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25, lw=0.6)

    # (d) Dirac solver scaling (memory & wall time)
    ax = axes[1, 1]
    ax.plot(sizes, times_mi, "o-", color="#2c3e50", lw=1.8, ms=5, label="Dirac MI (LU)")
    ax.plot(sizes, times_gm, "s--", color="#1f77b4", lw=1.7, ms=5, label="Dirac GMRES(30)")
    ax.plot(sizes, times_se, "^:", color="#d95f02", lw=1.7, ms=5, label="Dirac SE ($n=12$)")
    ax.set_xlabel(r"Cluster size $N$ (Au atoms, $\ell_{\max} = 5$)")
    ax.set_ylabel("Wall time (s)")
    ax.set_xticks(sizes)
    ax.set_title("(d) Dirac solver scaling (Au(001))")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25, lw=0.6)

    fig.tight_layout(pad=1.5)
    fig_path = report_dir / "v0.0.19_dirac_validation.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    print(f"Saved {json_path} and {fig_path}")


if __name__ == "__main__":
    main()
