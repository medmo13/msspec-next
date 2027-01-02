"""Generate the v0.0.46 Horizon 2 breakthroughs validation figure (2x2 panels)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
import numpy as np
from ase import Atoms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from msspec import (  # noqa: E402
    Cluster,
    ExchangeCorrelation,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
    TMatrixConfig,
    XASConfig,
    adjoint_ped_loss_and_grad,
    fit_structure,
    run_ped,
    run_xas,
    run_xas_aaa,
)
from msspec.phagen_bridge import RadialData, TMatrixData  # noqa: E402

OUT_PNG = Path(__file__).resolve().parent / "reports" / "v0.0.46_horizon2_breakthroughs.png"
OUT_JSON = Path(__file__).resolve().parent / "reports" / "v0.0.46_horizon2_breakthroughs.json"


def main() -> None:
    # --- Setup A: Cu4 asymmetric 3D cluster (incl. exact z-axis pair theta=pi) ---
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -2.55],
            [1.82, 1.79, -1.78],
            [-1.76, 1.85, -1.84],
        ]
    )
    clu = Cluster(
        atoms=Atoms("Cu4", positions=coords),
        absorber=0,
        mean_square_vibration=np.array([0.005, 0.006, 0.0055, 0.005]),
    )
    atypes = np.ones(4, dtype=np.int32)
    lmax = 3
    tl = np.array(
        [[0.18 + 0.14j], [0.11 + 0.09j], [0.05 + 0.04j], [0.02 + 0.015j]],
        dtype=np.complex128,
        order="F",
    )
    tmat = TMatrixData(
        k_wave=5.2 + 0.18j,
        lmax_type=np.array([lmax], dtype=np.int32),
        tl=tl,
        n_types=1,
        lmax_global=lmax,
    )
    rad = RadialData(regular=np.array([1.0 + 0.1j, 0.9 - 0.05j, 0.0, 0.0, 0.0]))
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=316.4,
        muffin_tin=MuffinTinConfig(interstitial_potential_ev=0.0),
        source=SourceConfig(
            photon_energy_ev=1253.6,
            theta_deg=-55.0,
            phi_deg=15.0,
            polarization=Polarization.UNPOLARIZED,
        ),
        tmatrix=TMatrixConfig(
            exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX,
            lmax_mode="imposed",
            lmaxt=lmax,
        ),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )

    th_g = np.array([0.0, 25.0, 50.0])
    ph_g = np.array([0.0, 32.0, 140.0])
    target = (
        run_ped(clu, atypes, tmat, rad, cfg, th_g, ph_g, z_surf=0.2).cross_section * 1.13 + 0.002
    )
    adj = adjoint_ped_loss_and_grad(
        clu, atypes, tmat, rad, cfg, th_g, ph_g, target_cross_section=target, z_surf=0.2
    )
    h = 1e-5
    g_fd = np.zeros_like(coords)
    for a in range(len(clu)):
        for c in range(3):
            pp, pm = coords.copy(), coords.copy()
            pp[a, c] += h
            pm[a, c] -= h
            cp = Cluster(
                atoms=Atoms("Cu4", positions=pp),
                absorber=0,
                mean_square_vibration=clu.mean_square_vibration,
            )
            cm = Cluster(
                atoms=Atoms("Cu4", positions=pm),
                absorber=0,
                mean_square_vibration=clu.mean_square_vibration,
            )
            fp = run_ped(cp, atypes, tmat, rad, cfg, th_g, ph_g, z_surf=0.2).cross_section
            fm = run_ped(cm, atypes, tmat, rad, cfg, th_g, ph_g, z_surf=0.2).cross_section
            g_fd[a, c] = (
                0.5 * float(np.sum((fp - target) ** 2)) - 0.5 * float(np.sum((fm - target) ** 2))
            ) / (2.0 * h)
    adj_rel_err = float(
        np.max(np.abs(adj.grad_coords - g_fd)) / max(float(np.max(np.abs(g_fd))), 1e-30)
    )

    # --- Setup B: L-BFGS-B (adjoint) vs Nelder-Mead convergence trace ---
    th_f = np.tile(np.array([15.0, 35.0, 58.0]), 3)
    ph_f = np.repeat(np.array([0.0, 60.0, 120.0]), 3)
    exp_y = run_ped(clu, atypes, tmat, rad, cfg, th_f, ph_f, z_surf=0.2).cross_section
    hist_adj: list[float] = []
    hist_nm: list[float] = []

    def _build(p: np.ndarray, hist: list[float]) -> Cluster:
        pos = coords.copy()
        pos[1, 2] += float(p[0])
        pos[2, 0] += float(p[1])
        pos[3, 1] += float(p[2])
        c = Cluster(
            atoms=Atoms("Cu4", positions=pos),
            absorber=0,
            mean_square_vibration=clu.mean_square_vibration,
        )
        y = run_ped(c, atypes, tmat, rad, cfg, th_f, ph_f, z_surf=0.2).cross_section
        r2_val = float(np.sum((y - exp_y) ** 2) / np.sum(exp_y**2))
        hist.append(r2_val)
        return c

    def _build_adj_clean(p: np.ndarray) -> Cluster:
        pos = coords.copy()
        pos[1, 2] += float(p[0])
        pos[2, 0] += float(p[1])
        pos[3, 1] += float(p[2])
        return Cluster(
            atoms=Atoms("Cu4", positions=pos),
            absorber=0,
            mean_square_vibration=clu.mean_square_vibration,
        )

    p0 = np.array([0.08, -0.07, 0.06])
    fit_structure(
        lambda p: _build(p, hist_adj),
        p0,
        th_f,
        exp_y,
        cfg,
        theta_deg=th_f,
        phi_deg=ph_f,
        tmatrix=tmat,
        radial=rad,
        metric="r2",
        use_adjoint=True,
        z_surf=0.2,
        maxiter=40,
    )
    # Re-run clean timing/eval count without extra FD logging inside _build
    fit_adj_clean = fit_structure(
        _build_adj_clean,
        p0,
        th_f,
        exp_y,
        cfg,
        theta_deg=th_f,
        phi_deg=ph_f,
        tmatrix=tmat,
        radial=rad,
        metric="r2",
        use_adjoint=True,
        z_surf=0.2,
        maxiter=40,
    )
    # Build exact per-solve monotone-best curve for adjoint
    adj_trace: list[float] = []
    # Deduplicate FD perturbation calls: keep only actual optimizer calls (every 7th starting at 0)
    for k in range(0, len(hist_adj), 7):
        v = hist_adj[k]
        adj_trace.append(v if not adj_trace else min(adj_trace[-1], v))

    fit_nm = fit_structure(
        lambda p: _build(p, hist_nm),
        p0,
        th_f,
        exp_y,
        cfg,
        theta_deg=th_f,
        phi_deg=ph_f,
        tmatrix=tmat,
        radial=rad,
        metric="r2",
        method="Nelder-Mead",
        z_surf=0.2,
        maxiter=200,
    )
    nm_trace: list[float] = []
    for v in hist_nm:
        nm_trace.append(v if not nm_trace else min(nm_trace[-1], v))

    # --- Setup C: 200-pt Cu K-edge XAS/EXAFS AAA continuation ---
    clu_x = Cluster(atoms=Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, -2.55]]), absorber=0)
    xcfg = XASConfig(
        level="1s",
        polarization="isotropic",
        tmatrix=TMatrixConfig(
            exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_REAL,
            lmax_mode="imposed",
            lmaxt=3,
        ),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    energies = np.linspace(40.0, 180.0, 200)
    t0 = time.perf_counter()
    dense = run_xas(clu_x, xcfg, energies, lmaxt_override=3)
    dt_dense = time.perf_counter() - t0
    t0 = time.perf_counter()
    fast, aaa_x = run_xas_aaa(clu_x, xcfg, energies, tol=1e-4, max_terms=24, lmaxt_override=3)
    dt_aaa = time.perf_counter() - t0
    aaa_rel_l2 = float(np.linalg.norm(fast.sigma - dense.sigma) / np.linalg.norm(dense.sigma))
    speedup = dt_dense / max(dt_aaa, 1e-9)
    pt_err = np.abs(fast.sigma - dense.sigma) / max(float(np.max(np.abs(dense.sigma))), 1e-30)

    # --- Plot 2x2 publication figure ---
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=180)
    fig.patch.set_facecolor("white")

    # (a) Adjoint vs Central FD gradient parity
    ax = axes[0, 0]
    gv_fd = g_fd.ravel()
    gv_ad = adj.grad_coords.ravel()
    lim = float(np.max(np.abs(gv_fd))) * 1.15
    ax.plot([-lim, lim], [-lim, lim], "--", color="#64748b", lw=1.2, label="y = x (exact)")
    ax.scatter(
        gv_fd, gv_ad, s=46, color="#0f766e", edgecolor="white", zorder=4, label="All 12 (3N) grads"
    )
    ax.set_title("(a) O(1) Adjoint vs Central FD (Cu₄, incl. z-axis)", fontsize=10.5, weight="bold")
    ax.set_xlabel("Central finite-difference ∂L/∂R (a.u./Å)")
    ax.set_ylabel("Exact adjoint ∂L/∂R (a.u./Å)")
    ax.text(
        0.04,
        0.84,
        f"max rel err = {adj_rel_err:.2e}\n1 LU factor / step",
        transform=ax.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f0fdfa", "ec": "#0f766e", "lw": 0.8},
    )
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, alpha=0.25)

    # (b) L-BFGS-B adjoint vs Nelder-Mead convergence
    ax = axes[0, 1]
    ax.semilogy(
        np.arange(1, len(nm_trace) + 1),
        nm_trace,
        color="#d97706",
        lw=2.0,
        label=f"Nelder-Mead ({fit_nm.n_eval} evals)",
    )
    ax.semilogy(
        np.arange(1, len(adj_trace) + 1),
        adj_trace,
        "o-",
        color="#0369a1",
        lw=2.0,
        ms=4,
        label=f"Adjoint L-BFGS-B ({fit_adj_clean.n_eval} evals)",
    )
    ax.set_title("(b) 3-Parameter Structure Fit Convergence (Cu₄)", fontsize=10.5, weight="bold")
    ax.set_xlabel("Optimizer evaluations (forward solves)")
    ax.set_ylabel("Best R₂ residual (log scale)")
    ratio = fit_nm.n_eval / max(fit_adj_clean.n_eval, 1)
    ax.text(
        0.48,
        0.52,
        f"{ratio:.1f}× fewer evaluations\nfinal R₂ = {fit_adj_clean.r_factor:.2e}",
        transform=ax.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#eff6ff", "ec": "#0369a1", "lw": 0.8},
    )
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, which="both", alpha=0.25)

    # (c) AAA vs dense 200-pt XAS/EXAFS
    ax = axes[1, 0]
    ax.plot(energies, dense.sigma, color="#334155", lw=2.1, label="Dense direct (200 solves)")
    ax.plot(
        energies,
        fast.sigma,
        "--",
        color="#dc2626",
        lw=1.5,
        label=f"AAA ({aaa_x.n_eval} solves, {aaa_x.support_z.size} support)",
    )
    sup_y = np.interp(aaa_x.support_z, energies, dense.sigma)
    ax.scatter(
        aaa_x.support_z,
        sup_y,
        s=34,
        color="#dc2626",
        edgecolor="white",
        zorder=5,
        label="AAA support nodes",
    )
    ax.set_title(
        "(c) AAA Rational Continuation (200-pt Cu K-edge XAS)", fontsize=10.5, weight="bold"
    )
    ax.set_xlabel("Kinetic energy E_k (eV)")
    ax.set_ylabel("Absorption cross section σ (a.u.)")
    ax.legend(loc="lower right", fontsize=8.2)
    ax.grid(True, alpha=0.25)

    # (d) Pointwise error vs 1e-3 target
    ax = axes[1, 1]
    ax.semilogy(
        energies, np.maximum(pt_err, 1e-12), color="#7c3aed", lw=1.6, label="Pointwise error"
    )
    ax.axhline(1e-3, color="#dc2626", ls="--", lw=1.2, label="10⁻³ target")
    ax.set_title("(d) AAA Pointwise Relative Error vs Target", fontsize=10.5, weight="bold")
    ax.set_xlabel("Kinetic energy E_k (eV)")
    ax.set_ylabel("|σ_AAA − σ_dense| / max(σ_dense)")
    ax.text(
        0.04,
        0.06,
        (
            f"rel L₂ = {aaa_rel_l2:.2e}\n"
            f"speedup = {speedup:.2f}× ({dt_dense:.2f} s → {dt_aaa:.2f} s)\n"
            f"poles cleaned = {aaa_x.n_cleaned}"
        ),
        transform=ax.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f5f3ff", "ec": "#7c3aed", "lw": 0.8},
    )
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, which="both", alpha=0.25)

    fig.suptitle(
        "msspec-next v0.0.46 — Horizon 2 Breakthroughs (Frozen ABI v17, Zero F77)",
        fontsize=12.5,
        weight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)

    summary = {
        "adjoint_max_rel_err": adj_rel_err,
        "lbfgsb_n_eval": int(fit_adj_clean.n_eval),
        "lbfgsb_r2": float(fit_adj_clean.r_factor),
        "nelder_mead_n_eval": int(fit_nm.n_eval),
        "nelder_mead_r2": float(fit_nm.r_factor),
        "eval_reduction_factor": float(ratio),
        "aaa_n_points": int(energies.size),
        "aaa_n_eval": int(aaa_x.n_eval),
        "aaa_n_support": int(aaa_x.support_z.size),
        "aaa_n_cleaned": int(aaa_x.n_cleaned),
        "aaa_rel_l2": aaa_rel_l2,
        "dense_time_s": float(dt_dense),
        "aaa_time_s": float(dt_aaa),
        "aaa_speedup": float(speedup),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved figure to {OUT_PNG}")


if __name__ == "__main__":
    main()
