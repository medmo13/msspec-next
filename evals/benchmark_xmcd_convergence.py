"""Large-cluster bcc Fe magnetic XMCD sum-rule convergence study (v0.0.31).

Benchmarks:
- Cluster-size convergence: O_h-symmetric bcc Fe(001) spheres N = 9, 15, 27, 51, 59 (lmax = 4)
  across E_k = 1..35 eV (18 points, 2 eV step) with radial LSDA (2.2 mu_B), HL_REAL, Block-GMRES.
- Complex-potential (HL_COMPLEX) comparison at N = 51, lmax = 4 using spin-polarized irreg_mag
  (asserts zero negative-XAS warnings and strictly positive sigma_plus / sigma_minus).
- Angular-momentum convergence: lmax = 3, 4, 5 at N = 51 (HL_REAL, Block-GMRES).
- Cumulative sum-rule integrals p(E_max), q(E_max) and comparison of m_orb / m_spin_eff against
  C. T. Chen et al., Phys. Rev. Lett. 75, 152 (1995).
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
    ExchangeCorrelation,
    MSAlgorithm,
    MuffinTinConfig,
    SolverConfig,
    TMatrixConfig,
)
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
                    r_key = round(float(np.linalg.norm(p)), 6)
                    shell_map.setdefault(r_key, []).append(p.tolist())
    pts: list[list[float]] = []
    for rk in sorted(shell_map)[:n_shells]:
        pts.extend(sorted(shell_map[rk]))
    return Cluster(atoms=Atoms(symbols=["Fe"] * len(pts), positions=pts), absorber=0)


def _rel_l2(a: np.ndarray, ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref))
    if denom <= 1e-30:
        return float(np.linalg.norm(a - ref))
    return float(np.linalg.norm(a - ref) / denom)


def _run_l3_l2_pair(
    cluster: Cluster,
    energies: np.ndarray,
    *,
    lmax: int,
    xc: ExchangeCorrelation,
    gmres_restart: int = 30,
    gmres_tol: float = 1e-8,
    moment_mu_b: float = 2.2,
) -> tuple[XMCDResult, XMCDResult, float, int]:
    """Run radial LSDA L3 (2p3/2) and L2 (2p1/2) XMCD pair and return wall time & warning count."""
    mt = MuffinTinConfig(relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": moment_mu_b})
    sol = SolverConfig(
        algorithm=MSAlgorithm.GMRES,
        gmres_restart=gmres_restart,
        gmres_tol=gmres_tol,
    )
    tm_l3 = TMatrixConfig(
        exchange_correlation=xc, imaginary_part_ev=0.4, lmax_mode="imposed", lmaxt=lmax
    )
    tm_l2 = TMatrixConfig(
        exchange_correlation=xc, imaginary_part_ev=0.8, lmax_mode="imposed", lmaxt=lmax
    )
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        l3 = run_xmcd(
            cluster,
            XASConfig(level="2p3/2", muffin_tin=mt, tmatrix=tm_l3, solver=sol),
            energies,
            lmaxt_override=lmax,
        )
        l2 = run_xmcd(
            cluster,
            XASConfig(level="2p1/2", muffin_tin=mt, tmatrix=tm_l2, solver=sol),
            energies,
            lmaxt_override=lmax,
        )
    dt = float(time.perf_counter() - t0)
    neg_warns = sum(1 for w in caught if "negative" in str(w.message).lower())
    return l3, l2, dt, neg_warns


def _sr_dict(l3: XMCDResult, l2: XMCDResult, n_holes: float = 3.39) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for mode in ("none", "separate_edges"):
        sr = xmcd_sum_rules(l3, l2, n_holes=n_holes, step_edge_mode=mode)
        out[mode] = {
            "p": sr.p,
            "q": sr.q,
            "r": sr.r,
            "m_orb_mu_b": sr.m_orb_mu_b,
            "m_spin_eff_mu_b": sr.m_spin_eff_mu_b,
            "m_orb_over_m_spin": sr.m_orb_over_m_spin,
        }
    return out


def _slice_xmcd(res: XMCDResult, mask: np.ndarray) -> XMCDResult:
    return XMCDResult(
        energies_ev=res.energies_ev[mask],
        sigma_plus=res.sigma_plus[mask],
        sigma_minus=res.sigma_minus[mask],
        algorithm=res.algorithm,
        metadata=res.metadata,
    )


def main() -> None:
    report_dir = Path(__file__).resolve().parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    energies = np.linspace(1.0, 35.0, 18)
    mask_25 = energies <= 25.0 + 1e-9
    n_holes = float(CHEN1995_REF["n_holes_3d"])

    # 1. Cluster-size convergence (N = 9, 15, 27, 51, 59 at lmax = 4, HL_REAL)
    shell_counts = (2, 3, 4, 5, 6)
    size_runs: list[dict[str, object]] = []
    l3_by_n: dict[int, XMCDResult] = {}
    l2_by_n: dict[int, XMCDResult] = {}
    for ns in shell_counts:
        clu = _bcc_fe_sphere(ns)
        n_at = len(clu)
        l3, l2, dt, nwarn = _run_l3_l2_pair(
            clu, energies, lmax=4, xc=ExchangeCorrelation.HEDIN_LUNDQVIST_REAL
        )
        l3_by_n[n_at] = l3
        l2_by_n[n_at] = l2
        sr_full_d = _sr_dict(l3, l2, n_holes)
        sr_near_d = _sr_dict(_slice_xmcd(l3, mask_25), _slice_xmcd(l2, mask_25), n_holes)
        size_runs.append(
            {
                "n_shells": ns,
                "n_atoms": n_at,
                "lmax": 4,
                "wall_s": dt,
                "neg_xas_warnings": nwarn,
                "min_sigma_plus": float(min(np.min(l3.sigma_plus), np.min(l2.sigma_plus))),
                "min_sigma_minus": float(min(np.min(l3.sigma_minus), np.min(l2.sigma_minus))),
                "l3_xmcd": l3.xmcd.tolist(),
                "l2_xmcd": l2.xmcd.tolist(),
                "l3_max_asymmetry": float(np.max(np.abs(l3.asymmetry))),
                "l2_max_asymmetry": float(np.max(np.abs(l2.asymmetry))),
                "sum_rules_full_1_35_ev": sr_full_d,
                "sum_rules_near_1_25_ev": sr_near_d,
            }
        )
        r35 = sr_full_d["none"]["m_orb_over_m_spin"]
        r25 = sr_near_d["none"]["m_orb_over_m_spin"]
        print(
            f"[size] N={n_at:2d} lmax=4 ({dt:5.1f}s) warn={nwarn} "
            f"ratio(1-35)={r35:+.4f} ratio(1-25)={r25:+.4f}",
            flush=True,
        )

    n_ref = max(l3_by_n.keys())
    for row in size_runs:
        n_at = int(row["n_atoms"])  # type: ignore[arg-type]
        row["l3_rel_l2_vs_n59"] = _rel_l2(l3_by_n[n_at].xmcd, l3_by_n[n_ref].xmcd)
        row["l2_rel_l2_vs_n59"] = _rel_l2(l2_by_n[n_at].xmcd, l2_by_n[n_ref].xmcd)

    # 2. HL_COMPLEX (irreg_mag) comparison at N = 51, lmax = 4
    clu_51 = _bcc_fe_sphere(5)
    assert len(clu_51) == 51
    l3_cx, l2_cx, dt_cx, warn_cx = _run_l3_l2_pair(
        clu_51, energies, lmax=4, xc=ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX
    )
    assert warn_cx == 0, f"Unexpected negative-XAS warning in HL_COMPLEX N=51: {warn_cx}"
    assert float(np.min(l3_cx.sigma_plus)) > 0.0 and float(np.min(l3_cx.sigma_minus)) > 0.0
    assert float(np.min(l2_cx.sigma_plus)) > 0.0 and float(np.min(l2_cx.sigma_minus)) > 0.0
    cx_summary = {
        "n_atoms": 51,
        "lmax": 4,
        "xc": "hedin_lundqvist_complex",
        "wall_s": dt_cx,
        "neg_xas_warnings": warn_cx,
        "min_sigma_plus": float(min(np.min(l3_cx.sigma_plus), np.min(l2_cx.sigma_plus))),
        "min_sigma_minus": float(min(np.min(l3_cx.sigma_minus), np.min(l2_cx.sigma_minus))),
        "l3_xmcd": l3_cx.xmcd.tolist(),
        "l2_xmcd": l2_cx.xmcd.tolist(),
        "l3_rel_l2_vs_hl_real": _rel_l2(l3_cx.xmcd, l3_by_n[51].xmcd),
        "l2_rel_l2_vs_hl_real": _rel_l2(l2_cx.xmcd, l2_by_n[51].xmcd),
        "sum_rules_full_1_35_ev": _sr_dict(l3_cx, l2_cx, n_holes),
        "sum_rules_near_1_25_ev": _sr_dict(
            _slice_xmcd(l3_cx, mask_25), _slice_xmcd(l2_cx, mask_25), n_holes
        ),
    }
    print(
        f"[HL_COMPLEX] N=51 lmax=4 ({dt_cx:5.1f}s) warn={warn_cx} "
        f"min_s={min(cx_summary['min_sigma_plus'], cx_summary['min_sigma_minus']):.3e} "
        f"ratio(1-35)={cx_summary['sum_rules_full_1_35_ev']['none']['m_orb_over_m_spin']:+.4f}",  # type: ignore[index]
        flush=True,
    )

    # 3. Angular-momentum convergence (lmax = 3, 4, 5 at N = 51, HL_REAL)
    lmax_runs: list[dict[str, object]] = []
    l3_by_l: dict[int, XMCDResult] = {}
    l2_by_l: dict[int, XMCDResult] = {}
    for lmax in (3, 4, 5):
        if lmax == 4:
            l3_l, l2_l = l3_by_n[51], l2_by_n[51]
            dt_l = float(next(r["wall_s"] for r in size_runs if r["n_atoms"] == 51))  # type: ignore[arg-type]
            warn_l = int(next(r["neg_xas_warnings"] for r in size_runs if r["n_atoms"] == 51))  # type: ignore[arg-type]
        else:
            l3_l, l2_l, dt_l, warn_l = _run_l3_l2_pair(
                clu_51, energies, lmax=lmax, xc=ExchangeCorrelation.HEDIN_LUNDQVIST_REAL
            )
        l3_by_l[lmax] = l3_l
        l2_by_l[lmax] = l2_l
        lmax_runs.append(
            {
                "n_atoms": 51,
                "lmax": lmax,
                "wall_s": dt_l,
                "neg_xas_warnings": warn_l,
                "l3_xmcd": l3_l.xmcd.tolist(),
                "l2_xmcd": l2_l.xmcd.tolist(),
                "sum_rules_full_1_35_ev": _sr_dict(l3_l, l2_l, n_holes),
                "sum_rules_near_1_25_ev": _sr_dict(
                    _slice_xmcd(l3_l, mask_25), _slice_xmcd(l2_l, mask_25), n_holes
                ),
            }
        )
        print(
            f"[lmax] N=51 lmax={lmax} ({dt_l:5.1f}s) warn={warn_l} "
            f"ratio(1-35)={lmax_runs[-1]['sum_rules_full_1_35_ev']['none']['m_orb_over_m_spin']:+.4f}",  # type: ignore[index]
            flush=True,
        )

    for row in lmax_runs:
        lm = int(row["lmax"])  # type: ignore[arg-type]
        row["l3_rel_l2_vs_lmax5"] = _rel_l2(l3_by_l[lm].xmcd, l3_by_l[5].xmcd)
        row["l2_rel_l2_vs_lmax5"] = _rel_l2(l2_by_l[lm].xmcd, l2_by_l[5].xmcd)

    # 4. Cumulative sum-rule integrals p(E_max), q(E_max) at N = 51, lmax = 4
    cum_e: list[float] = []
    cum_p: list[float] = []
    cum_q: list[float] = []
    cum_p_cx: list[float] = []
    cum_q_cx: list[float] = []
    for k in range(2, energies.size + 1):
        sl = slice(0, k)
        p_r = float(np.trapezoid(l3_by_n[51].xmcd[sl], energies[sl]))
        q_r = p_r + float(np.trapezoid(l2_by_n[51].xmcd[sl], energies[sl]))
        p_c = float(np.trapezoid(l3_cx.xmcd[sl], energies[sl]))
        q_c = p_c + float(np.trapezoid(l2_cx.xmcd[sl], energies[sl]))
        cum_e.append(float(energies[k - 1]))
        cum_p.append(p_r)
        cum_q.append(q_r)
        cum_p_cx.append(p_c)
        cum_q_cx.append(q_c)

    summary = {
        "version": "0.0.31",
        "system": "bcc Fe(001), a = 2.866 A, radial LSDA 2.2 mu_B",
        "energies_ev": energies.tolist(),
        "chen1995_reference": CHEN1995_REF,
        "cluster_size_convergence": size_runs,
        "hl_complex_n51_lmax4": cx_summary,
        "lmax_convergence_n51": lmax_runs,
        "cumulative_integrals_n51_lmax4": {
            "e_max_ev": cum_e,
            "p_hl_real": cum_p,
            "q_hl_real": cum_q,
            "p_hl_complex": cum_p_cx,
            "q_hl_complex": cum_q_cx,
        },
    }
    json_path = report_dir / "v0.0.31_xmcd_convergence.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # 4-panel publication-grade figure
    plt.rcParams.update({"font.size": 9.3, "axes.linewidth": 0.9})
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.0))

    # (a) L3 & L2 XMCD spectral convergence vs cluster size N
    ax = axes[0, 0]
    palette = {9: "#a6bddb", 15: "#74a9cf", 27: "#3690c0", 51: "#0570b0", 59: "#034e7b"}
    for n_at in (9, 27, 51, 59):
        c_col = palette[n_at]
        lw = 1.9 if n_at == 59 else (1.5 if n_at == 51 else 1.2)
        ls = "-" if n_at in (51, 59) else "--"
        ax.plot(
            energies,
            l3_by_n[n_at].xmcd * 1e3,
            color=c_col,
            lw=lw,
            ls=ls,
            label=rf"$L_3,\ N={n_at}$",
        )
    for n_at in (51, 59):
        ax.plot(
            energies,
            l2_by_n[n_at].xmcd * 1e3,
            color="#c0392b" if n_at == 59 else "#e67e22",
            lw=1.5 if n_at == 59 else 1.2,
            ls=":" if n_at == 51 else "-.",
            label=rf"$L_2,\ N={n_at}$",
        )
    ax.axhline(0.0, color="k", lw=0.65)
    ax.set_xlabel("Kinetic energy (eV)")
    ax.set_ylabel(r"XMCD ($\times 10^{-3}$ a.u.)")
    ax.set_title(r"(a) bcc Fe XMCD vs. cluster size ($\ell_{\max}=4$, HL$_{\mathrm{real}}$)")
    ax.legend(frameon=False, fontsize=7.6, ncol=2)
    ax.grid(alpha=0.25, lw=0.6)

    # (b) N = 51 lmax = 3, 4, 5 and HL_COMPLEX (irreg_mag) comparison
    ax = axes[0, 1]
    l_styles = {
        3: ("#888888", ":", 1.3, r"$\ell_{\max}=3$ (HL$_{\mathrm{real}}$)"),
        4: ("#1f4e79", "-", 1.7, r"$\ell_{\max}=4$ (HL$_{\mathrm{real}}$)"),
        5: ("#0b2545", "--", 1.5, r"$\ell_{\max}=5$ (HL$_{\mathrm{real}}$)"),
    }
    for lm, (col, ls, lw, lbl) in l_styles.items():
        ax.plot(energies, l3_by_l[lm].xmcd * 1e3, color=col, ls=ls, lw=lw, label=lbl)
    ax.plot(
        energies,
        l3_cx.xmcd * 1e3,
        "o-",
        color="#c0392b",
        lw=1.3,
        ms=3.2,
        label=r"$\ell_{\max}=4$ (HL$_{\mathrm{cplx}}$, irreg$_{\mathrm{mag}}$)",
    )
    ax.axhline(0.0, color="k", lw=0.65)
    ax.set_xlabel("Kinetic energy (eV)")
    ax.set_ylabel(r"$L_3$ XMCD ($\times 10^{-3}$ a.u.)")
    ax.set_title(r"(b) $N=51$: $\ell_{\max}$ convergence & HL$_{\mathrm{complex}}$")
    ax.legend(frameon=False, fontsize=7.6)
    ax.grid(alpha=0.25, lw=0.6)

    # (c) Spectral relative L2 vs N=59 and m_orb / m_spin_eff vs N
    ax = axes[1, 0]
    ns_all = [int(r["n_atoms"]) for r in size_runs]  # type: ignore[arg-type]
    ns_sub = [n for n in ns_all if n < n_ref]
    l2_errs = [float(r["l3_rel_l2_vs_n59"]) for r in size_runs if int(r["n_atoms"]) < n_ref]  # type: ignore[arg-type]
    ratios_35 = [
        float(r["sum_rules_full_1_35_ev"]["none"]["m_orb_over_m_spin"])  # type: ignore[index]
        for r in size_runs
    ]
    ratios_25 = [
        float(r["sum_rules_near_1_25_ev"]["none"]["m_orb_over_m_spin"])  # type: ignore[index]
        for r in size_runs
    ]
    ax.plot(
        ns_sub, l2_errs, "o-", color="#1f4e79", lw=1.7, ms=5, label=r"rel $L_2$ vs. $N=59$ ($L_3$)"
    )
    ax.set_xlabel(r"Cluster size $N$ (bcc Fe atoms, $\ell_{\max}=4$)")
    ax.set_ylabel(r"Relative $L_2$ difference vs. $N=59$", color="#1f4e79")
    ax.tick_params(axis="y", labelcolor="#1f4e79")
    ax.set_xticks(ns_all)
    ax2 = ax.twinx()
    ax2.plot(
        ns_all, ratios_35, "s--", color="#c0392b", lw=1.5, ms=4.5, label=r"$m_L/m_S$ (1–35 eV)"
    )
    ax2.plot(ns_all, ratios_25, "^:", color="#e67e22", lw=1.4, ms=4.5, label=r"$m_L/m_S$ (1–25 eV)")
    ax2.axhline(
        float(CHEN1995_REF["m_orb_over_m_spin"]),
        color="#2e7d32",
        lw=1.2,
        ls="-.",
        label=r"Chen et al. (0.043)",
    )
    ax2.set_ylabel(r"$m_{\mathrm{orb}} / m_{\mathrm{spin}}^{\mathrm{eff}}$", color="#c0392b")
    ax2.tick_params(axis="y", labelcolor="#c0392b")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2_lbl = ax2.get_legend_handles_labels()
    ax.set_ylim(0.22, 0.70)
    ax2.set_ylim(-0.10, 0.32)
    ax.legend(h1 + h2, l1 + l2_lbl, frameon=False, fontsize=7.3, loc="lower left", ncol=2)
    ax.set_title(r"(c) Convergence & sum-rule ratio vs. $N$")
    ax.grid(alpha=0.25, lw=0.6)

    # (d) Cumulative sum-rule integrals p(E_max), q(E_max) at N = 51, lmax = 4
    ax = axes[1, 1]
    ax.plot(
        cum_e,
        np.array(cum_p) * 1e4,
        "o-",
        color="#1f4e79",
        lw=1.6,
        ms=3.5,
        label=r"$p(E_{\max})$ HL$_{\mathrm{real}}$",
    )
    ax.plot(
        cum_e,
        np.array(cum_q) * 1e4,
        "s-",
        color="#2e7d32",
        lw=1.5,
        ms=3.5,
        label=r"$q(E_{\max})$ HL$_{\mathrm{real}}$",
    )
    ax.plot(
        cum_e,
        np.array(cum_p_cx) * 1e4,
        "^--",
        color="#c0392b",
        lw=1.3,
        ms=3.2,
        label=r"$p(E_{\max})$ HL$_{\mathrm{cplx}}$",
    )
    ax.plot(
        cum_e,
        np.array(cum_q_cx) * 1e4,
        "v:",
        color="#e67e22",
        lw=1.3,
        ms=3.2,
        label=r"$q(E_{\max})$ HL$_{\mathrm{cplx}}$",
    )
    ax.axhline(0.0, color="k", lw=0.65)
    ax.set_xlabel(r"Upper energy cutoff $E_{\max}$ (eV)")
    ax.set_ylabel(r"Integral ($\times 10^{-4}$ a.u.$\cdot$eV)")
    ax.set_title(r"(d) Cumulative $p, q$ integrals ($N=51$, $\ell_{\max}=4$)")
    ax.legend(frameon=False, fontsize=7.6)
    ax.grid(alpha=0.25, lw=0.6)

    fig.tight_layout(pad=1.5)
    fig_path = report_dir / "v0.0.31_xmcd_convergence.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)

    print(f"Saved {json_path} and {fig_path}")


if __name__ == "__main__":
    main()
