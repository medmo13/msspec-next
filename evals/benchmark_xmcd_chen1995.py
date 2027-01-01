"""Quantitative bcc Fe L2,3 XMCD sum-rule benchmark against Chen et al. (PRL 75, 152 (1995)).

Uses the v0.0.32 external spin-resolved potential interface (SpinResolvedPotential, C ABI v16)
and self-consistent spin-polarized 3d white-line potential builder (build_scf_3d_potential).
"""

from __future__ import annotations

import json
import time
import warnings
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
    SolverConfig,
    TMatrixConfig,
)
from msspec.phagen import RY_TO_EV
from msspec.potential import build_scf_3d_potential
from msspec.xas import XASConfig, XMCDResult, run_xmcd, xmcd_sum_rules

CHEN1995_REF = {
    "citation": "C. T. Chen et al., Phys. Rev. Lett. 75, 152 (1995)",
    "l3_edge_ev": 706.8,
    "l2_edge_ev": 719.9,
    "m_spin_mu_b": 1.98,
    "m_orb_mu_b": 0.085,
    "m_orb_over_m_spin": 0.043,
    "n_holes_3d": 3.39,
}


def _bcc_fe_sphere(n_shells: int, a_bcc: float = 2.866) -> Cluster:
    """Build an exact O_h-symmetric bcc Fe sphere from complete radial shells."""
    shell_map: dict[float, list[list[float]]] = {}
    lim = 4
    for ix in range(-lim, lim + 1):
        for iy in range(-lim, lim + 1):
            for iz in range(-lim, lim + 1):
                for fx, fy, fz in ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)):
                    p = np.array([ix + fx, iy + fy, iz + fz], dtype=np.float64) * a_bcc
                    rk = round(float(np.linalg.norm(p)), 6)
                    shell_map.setdefault(rk, []).append(p.tolist())
    pts: list[list[float]] = []
    for rk in sorted(shell_map)[:n_shells]:
        pts.extend(sorted(shell_map[rk]))
    return Cluster(atoms=Atoms(symbols=["Fe"] * len(pts), positions=pts), absorber=0)


def _run_pair(
    cluster: Cluster,
    potential: object,
    energies_above_ef: np.ndarray,
    *,
    lmax: int = 3,
    gamma_l3_ev: float = 0.4,
    gamma_l2_ev: float = 0.6,
    moment_sign: float = 1.0,
) -> tuple[XMCDResult, XMCDResult, float, int]:
    from msspec.potential import SitePotential, SpinResolvedPotential

    assert isinstance(potential, SpinResolvedPotential)
    if moment_sign < 0.0:
        flipped_sites = {
            k: SitePotential.from_v_avg_b_xc(
                s.symbol, s.z_nuc, s.r_mesh_bohr, s.v_avg_ry, -s.b_xc_ry, s.r_mt_bohr
            )
            for k, s in potential.sites.items()
        }
        pot_use = SpinResolvedPotential(
            sites=flipped_sites,
            v_con_ry=potential.v_con_ry,
            e_fermi_ry=potential.e_fermi_ry,
            metadata=potential.metadata,
        )
    else:
        pot_use = potential

    mt = MuffinTinConfig(relativistic_mode="dirac")
    sol = SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=30, gmres_tol=1e-10)
    tm_l3 = TMatrixConfig(imaginary_part_ev=gamma_l3_ev, lmax_mode="imposed", lmaxt=lmax)
    tm_l2 = TMatrixConfig(imaginary_part_ev=gamma_l2_ev, lmax_mode="imposed", lmaxt=lmax)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        l3 = run_xmcd(
            cluster,
            XASConfig(level="2p3/2", muffin_tin=mt, tmatrix=tm_l3, solver=sol),
            energies_above_ef,
            lmaxt_override=lmax,
            potential=pot_use,
            energy_reference="fermi",
        )
        l2 = run_xmcd(
            cluster,
            XASConfig(level="2p1/2", muffin_tin=mt, tmatrix=tm_l2, solver=sol),
            energies_above_ef,
            lmaxt_override=lmax,
            potential=pot_use,
            energy_reference="fermi",
        )
    dt = float(time.perf_counter() - t0)
    neg_warns = sum(1 for w in caught if "negative" in str(w.message).lower())
    return l3, l2, dt, neg_warns


def main() -> None:
    report_dir = Path(__file__).resolve().parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    n_holes = float(CHEN1995_REF["n_holes_3d"])
    pot, scf = build_scf_3d_potential(
        "Fe", 26, target_moment_mu_b=2.2, target_d_holes=n_holes, r_mt_bohr=2.35, nr=400
    )
    print(
        f"[SCF] converged={scf.converged} iters={scf.n_iters} E_F={scf.e_fermi_ev:.3f} eV "
        f"m_spin={scf.m_spin_scf_mu_b:.4f} mu_B split={scf.exchange_splitting_ev:.3f} eV",
        flush=True,
    )

    energies = np.linspace(0.25, 18.0, 36)
    runs: list[dict[str, object]] = []
    l3_by_n: dict[int, XMCDResult] = {}
    l2_by_n: dict[int, XMCDResult] = {}

    for ns in (2, 4, 5):
        clu = _bcc_fe_sphere(ns)
        n_at = len(clu)
        l3, l2, dt, nwarn = _run_pair(clu, pot, energies, lmax=3)
        assert nwarn == 0, f"Unexpected negative-XAS warning at N={n_at}: {nwarn}"
        assert float(np.min(l3.sigma_plus)) > 0.0 and float(np.min(l3.sigma_minus)) > 0.0
        assert float(np.min(l2.sigma_plus)) > 0.0 and float(np.min(l2.sigma_minus)) > 0.0
        l3_by_n[n_at] = l3
        l2_by_n[n_at] = l2

        flip_err = None
        if n_at == 9:
            l3_m, l2_m, _, _ = _run_pair(clu, pot, energies, lmax=3, moment_sign=-1.0)
            flip_err = float(
                max(
                    np.max(np.abs(l3.xmcd + l3_m.xmcd)) / np.max(np.abs(l3.xas_avg)),
                    np.max(np.abs(l2.xmcd + l2_m.xmcd)) / np.max(np.abs(l2.xas_avg)),
                )
            )
            assert flip_err < 1e-12, f"Flip antisymmetry failed: {flip_err:.3e}"

        sr_none = xmcd_sum_rules(l3, l2, n_holes=n_holes, step_edge_mode="none")
        sr_sep = xmcd_sum_rules(l3, l2, n_holes=n_holes, step_edge_mode="separate_edges")
        runs.append(
            {
                "n_shells": ns,
                "n_atoms": n_at,
                "lmax": 3,
                "wall_s": dt,
                "neg_xas_warnings": nwarn,
                "flip_antisymmetry_err": flip_err,
                "min_sigma_plus": float(min(np.min(l3.sigma_plus), np.min(l2.sigma_plus))),
                "min_sigma_minus": float(min(np.min(l3.sigma_minus), np.min(l2.sigma_minus))),
                "l3_xas_avg": l3.xas_avg.tolist(),
                "l2_xas_avg": l2.xas_avg.tolist(),
                "l3_xmcd": l3.xmcd.tolist(),
                "l2_xmcd": l2.xmcd.tolist(),
                "sum_rules_none": {
                    "p": sr_none.p,
                    "q": sr_none.q,
                    "r": sr_none.r,
                    "m_orb_mu_b": sr_none.m_orb_mu_b,
                    "m_spin_eff_mu_b": sr_none.m_spin_eff_mu_b,
                    "m_orb_over_m_spin": sr_none.m_orb_over_m_spin,
                },
                "sum_rules_separate_edges": {
                    "p": sr_sep.p,
                    "q": sr_sep.q,
                    "r": sr_sep.r,
                    "m_orb_mu_b": sr_sep.m_orb_mu_b,
                    "m_spin_eff_mu_b": sr_sep.m_spin_eff_mu_b,
                    "m_orb_over_m_spin": sr_sep.m_orb_over_m_spin,
                },
            }
        )
        print(
            f"[N={n_at:2d}] ({dt:5.1f}s) warn={nwarn} "
            f"none: m_s={sr_none.m_spin_eff_mu_b:+.3f} m_l={sr_none.m_orb_mu_b:+.4f} "
            f"ratio={sr_none.m_orb_over_m_spin:+.4f} | "
            f"sep: m_s={sr_sep.m_spin_eff_mu_b:+.3f} m_l={sr_sep.m_orb_mu_b:+.4f} "
            f"ratio={sr_sep.m_orb_over_m_spin:+.4f}",
            flush=True,
        )

    # Cumulative p(E_max) and q(E_max) at largest cluster (N=51)
    l3_51, l2_51 = l3_by_n[51], l2_by_n[51]
    cum_e: list[float] = []
    cum_p: list[float] = []
    cum_q: list[float] = []
    for k in range(2, energies.size + 1):
        sl = slice(0, k)
        pv = float(np.trapezoid(l3_51.xmcd[sl], energies[sl]))
        qv = pv + float(np.trapezoid(l2_51.xmcd[sl], energies[sl]))
        cum_e.append(float(energies[k - 1]))
        cum_p.append(pv)
        cum_q.append(qv)

    summary = {
        "version": "0.0.32",
        "system": "bcc Fe(001), a = 2.866 A, SCF spin-polarized 3d white-line potential",
        "chen1995_reference": CHEN1995_REF,
        "scf": {
            "converged": scf.converged,
            "n_iters": scf.n_iters,
            "e_fermi_ev": scf.e_fermi_ev,
            "m_spin_scf_mu_b": scf.m_spin_scf_mu_b,
            "n_holes_3d": scf.n_holes_3d,
            "exchange_splitting_ev": scf.exchange_splitting_ev,
        },
        "energies_above_ef_ev": energies.tolist(),
        "cluster_runs": runs,
        "cumulative_integrals_n51": {
            "e_max_ev": cum_e,
            "p": cum_p,
            "q": cum_q,
        },
    }
    json_path = report_dir / "v0.0.32_xmcd_chen1995.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # 4-panel publication-grade figure
    fe_site = pot.sites["Fe"]
    plt.rcParams.update({"font.size": 9.3, "axes.linewidth": 0.9})
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.0))

    # (a) SCF 3d spin-resolved DOS with E_F + inset B_xc(r)
    ax = axes[0, 0]
    ax.fill_between(
        scf.dos_energies_ev, scf.dos_up, color="#1f4e79", alpha=0.22, label=r"$3d_\uparrow$ (maj.)"
    )
    ax.plot(scf.dos_energies_ev, scf.dos_up, color="#1f4e79", lw=1.7)
    ax.fill_between(
        scf.dos_energies_ev,
        -scf.dos_dn,
        color="#c0392b",
        alpha=0.22,
        label=r"$3d_\downarrow$ (min.)",
    )
    ax.plot(scf.dos_energies_ev, -scf.dos_dn, color="#c0392b", lw=1.7)
    ax.axvline(
        scf.e_fermi_ev, color="#222222", lw=1.3, ls="--", label=rf"$E_F = {scf.e_fermi_ev:.2f}$ eV"
    )
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_xlabel("Energy above muffin-tin zero (eV)")
    ax.set_ylabel("3d partial DOS (states/eV)")
    ax.set_title(rf"(a) SCF bcc Fe $3d$ DOS ($\Delta_{{ex}} = {scf.exchange_splitting_ev:.2f}$ eV)")
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")
    ax.grid(alpha=0.25, lw=0.6)
    ax_in = ax.inset_axes([0.57, 0.13, 0.39, 0.30])
    ax_in.plot(fe_site.r_mesh_bohr, fe_site.b_xc_ry * RY_TO_EV, color="#2e7d32", lw=1.4)
    ax_in.set_xlabel(r"$r$ (Bohr)", fontsize=7)
    ax_in.set_ylabel(r"$B_{xc}$ (eV)", fontsize=7)
    ax_in.tick_params(labelsize=6.5)
    ax_in.grid(alpha=0.25, lw=0.5)

    # (b) L3 & L2 white-line XAS and XMCD spectra vs E - E_F (N = 9, 27, 51)
    ax = axes[0, 1]
    styles = {9: ("#74a9cf", ":", 1.3), 27: ("#2b8cbe", "--", 1.5), 51: ("#045a8d", "-", 1.9)}
    for n_at, (col, ls, lw) in styles.items():
        ax.plot(
            energies, l3_by_n[n_at].xmcd * 1e2, color=col, ls=ls, lw=lw, label=rf"$L_3,\ N={n_at}$"
        )
    ax.plot(energies, l2_51.xmcd * 1e2, color="#c0392b", ls="-", lw=1.7, label=r"$L_2,\ N=51$")
    ax.axhline(0.0, color="k", lw=0.65)
    ax.set_xlabel(r"Energy above $E_F$ (eV)")
    ax.set_ylabel(r"XMCD ($\times 10^{-2}$ a.u.)")
    ax.set_title(r"(b) White-line $L_{2,3}$ XMCD ($N=9, 27, 51$, $\ell_{\max}=3$)")
    ax.legend(frameon=False, fontsize=7.6, loc="lower right")
    ax.grid(alpha=0.25, lw=0.6)

    # (c) Cumulative p(E_max) and q(E_max) at N = 51
    ax = axes[1, 0]
    ax.plot(
        cum_e,
        np.array(cum_p) * 1e2,
        "o-",
        color="#1f4e79",
        lw=1.7,
        ms=3.5,
        label=r"$p(E_{\max})$ ($L_3$)",
    )
    ax.plot(
        cum_e,
        np.array(cum_q) * 1e2,
        "s--",
        color="#2e7d32",
        lw=1.6,
        ms=3.5,
        label=r"$q(E_{\max})$ ($L_3+L_2$)",
    )
    ax.axhline(0.0, color="k", lw=0.65)
    ax.set_xlabel(r"Upper energy cutoff $E_{\max} - E_F$ (eV)")
    ax.set_ylabel(r"Integral ($\times 10^{-2}$ a.u.$\cdot$eV)")
    ax.set_title(r"(c) Cumulative $p, q$ white-line plateau ($N=51$)")
    ax.legend(frameon=False, fontsize=8.0, loc="best")
    ax.grid(alpha=0.25, lw=0.6)

    # (d) Extracted m_spin_eff and m_orb/m_spin vs Chen et al. (1995)
    ax = axes[1, 1]
    labels = [f"N={r['n_atoms']}" for r in runs] + ["Chen 1995"]
    x_pos = np.arange(len(labels))
    m_s_vals = [abs(float(r["sum_rules_none"]["m_spin_eff_mu_b"])) for r in runs] + [  # type: ignore[index]
        float(CHEN1995_REF["m_spin_mu_b"])
    ]
    ratio_vals = [float(r["sum_rules_none"]["m_orb_over_m_spin"]) for r in runs] + [  # type: ignore[index]
        float(CHEN1995_REF["m_orb_over_m_spin"])
    ]
    colors_bar = ["#3690c0", "#0570b0", "#034e7b", "#2e7d32"]
    bars = ax.bar(
        x_pos,
        m_s_vals,
        width=0.52,
        color=colors_bar,
        alpha=0.88,
        label=r"$|m_{\mathrm{spin}}^{\mathrm{eff}}|$ ($\mu_B$)",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"$|m_{\mathrm{spin}}^{\mathrm{eff}}|$ ($\mu_B$)")
    ax.set_ylim(0.0, max(m_s_vals) * 1.28)
    for bar, val, rat in zip(bars, m_s_vals, ratio_vals, strict=True):
        ax.text(
            bar.get_x() + 0.5 * bar.get_width(),
            val + 0.04 * max(m_s_vals),
            f"{val:.2f}\n({rat:+.3f})",
            ha="center",
            va="bottom",
            fontsize=7.3,
        )
    ax.set_title(r"(d) Sum-rule $|m_{\mathrm{spin}}^{\mathrm{eff}}|$ & ($m_L/m_S$) vs. Chen 1995")
    ax.grid(axis="y", alpha=0.25, lw=0.6)

    fig.tight_layout(pad=1.5)
    fig_path = report_dir / "v0.0.32_xmcd_chen1995.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)

    print(f"Saved {json_path} and {fig_path}")


if __name__ == "__main__":
    main()
