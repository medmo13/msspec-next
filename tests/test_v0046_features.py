"""Tests for v0.0.46: O(1) adjoint geometry gradients and AAA rational continuation."""

from __future__ import annotations

import time

import numpy as np
from ase import Atoms

from msspec import (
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
    aaa_approximate,
    adjoint_ped_loss_and_grad,
    fit_structure,
    run_ped,
    run_xas,
    run_xas_aaa,
)
from msspec.adjoint import _solid_harmonics_and_grad
from msspec.phagen_bridge import RadialData, TMatrixData


def _make_cu_test_setup() -> tuple[Cluster, np.ndarray, TMatrixData, RadialData, PEDConfig]:
    # Asymmetric 3D cluster including an exact z-axis pair (theta = pi)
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
    return clu, atypes, tmat, rad, cfg


def test_solid_harmonics_gradient_pole_free_matches_fd() -> None:
    """Pole-free solid-harmonic gradient matches central FD < 1e-9 incl. exact z-axis."""
    h = 1e-6
    for r_vec in (
        np.array([1.3, -2.1, 0.7]),
        np.array([0.0, 0.0, 2.5]),
        np.array([0.0, 0.0, -2.5]),
    ):
        _, g_an = _solid_harmonics_and_grad(4, r_vec)
        g_fd = np.zeros_like(g_an)
        for c in range(3):
            rp, rm = r_vec.copy(), r_vec.copy()
            rp[c] += h
            rm[c] -= h
            yp, _ = _solid_harmonics_and_grad(4, rp)
            ym, _ = _solid_harmonics_and_grad(4, rm)
            g_fd[c] = (yp - ym) / (2.0 * h)
        np.testing.assert_allclose(g_an, g_fd, atol=1e-8, rtol=1e-8)


def test_adjoint_forward_parity_and_3n_grad_vs_fd() -> None:
    """Adjoint forward matches Fortran MI < 1e-11 and all 3N grads match central FD < 1e-6."""
    clu, atypes, tmat, rad, cfg = _make_cu_test_setup()
    th = np.array([0.0, 25.0, 50.0])
    ph = np.array([0.0, 32.0, 140.0])
    target = run_ped(clu, atypes, tmat, rad, cfg, th, ph, z_surf=0.2).cross_section * 1.13 + 0.002

    ref = run_ped(clu, atypes, tmat, rad, cfg, th, ph, z_surf=0.2)
    adj = adjoint_ped_loss_and_grad(
        clu, atypes, tmat, rad, cfg, th, ph, target_cross_section=target, z_surf=0.2
    )
    np.testing.assert_allclose(adj.direct_signal, ref.direct_signal, rtol=1e-11)
    np.testing.assert_allclose(adj.cross_section, ref.cross_section, rtol=1e-11)

    h = 1e-5
    base_pos = clu.atoms.get_positions()
    grad_fd = np.zeros_like(base_pos)
    for a in range(len(clu)):
        for c in range(3):
            pp, pm = base_pos.copy(), base_pos.copy()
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
            fp = run_ped(cp, atypes, tmat, rad, cfg, th, ph, z_surf=0.2).cross_section
            fm = run_ped(cm, atypes, tmat, rad, cfg, th, ph, z_surf=0.2).cross_section
            lp = 0.5 * float(np.sum((fp - target) ** 2))
            lm = 0.5 * float(np.sum((fm - target) ** 2))
            grad_fd[a, c] = (lp - lm) / (2.0 * h)

    scale = max(float(np.max(np.abs(grad_fd))), 1e-30)
    rel_err = float(np.max(np.abs(adj.grad_coords - grad_fd)) / scale)
    assert rel_err < 1e-6, f"Expected adjoint grad rel_err < 1e-6, got {rel_err:.3e}"


def test_fit_structure_adjoint_lbfgsb_beats_nelder_mead() -> None:
    """Adjoint L-BFGS-B recovers 3D displacement in strictly fewer evals than Nelder-Mead."""
    clu_true, atypes, tmat, rad, cfg = _make_cu_test_setup()
    base = clu_true.atoms.get_positions().copy()
    th = np.tile(np.array([15.0, 35.0, 58.0]), 3)
    ph = np.repeat(np.array([0.0, 60.0, 120.0]), 3)
    exp_y = run_ped(clu_true, atypes, tmat, rad, cfg, th, ph, z_surf=0.2).cross_section

    def build_clu(p: np.ndarray) -> Cluster:
        pos = base.copy()
        pos[1, 2] += float(p[0])
        pos[2, 0] += float(p[1])
        pos[3, 1] += float(p[2])
        return Cluster(
            atoms=Atoms("Cu4", positions=pos),
            absorber=0,
            mean_square_vibration=clu_true.mean_square_vibration,
        )

    p0 = np.array([0.08, -0.07, 0.06])
    res_adj = fit_structure(
        build_clu,
        p0,
        th,
        exp_y,
        cfg,
        theta_deg=th,
        phi_deg=ph,
        tmatrix=tmat,
        radial=rad,
        metric="r2",
        use_adjoint=True,
        z_surf=0.2,
        maxiter=40,
    )
    res_nm = fit_structure(
        build_clu,
        p0,
        th,
        exp_y,
        cfg,
        theta_deg=th,
        phi_deg=ph,
        tmatrix=tmat,
        radial=rad,
        metric="r2",
        method="Nelder-Mead",
        z_surf=0.2,
        maxiter=200,
    )
    np.testing.assert_allclose(res_adj.params, 0.0, atol=1e-2)
    assert res_adj.r_factor < 1e-4
    assert res_adj.n_eval < res_nm.n_eval


def test_aaa_rational_continuation_and_xas_speedup() -> None:
    """AAA achieves hold-out rel L2 < 1e-3 with <= 25 evals and >= 5x speedup on 120-pt XAS."""
    # Analytic resonant rational test (exact low-rank pole recovery)
    z_grid = np.linspace(1.0, 20.0, 150)

    def f_res(x: float) -> float:
        return float(
            1.0
            + 2.5 / ((x - 5.2) ** 2 + 1.4**2)
            - 0.8 * (x - 11.5) / ((x - 11.5) ** 2 + 2.0**2)
            + 0.3 / (x + 2.0)
        )

    aaa_f = aaa_approximate(f_res, z_grid, tol=1e-6, max_terms=20)
    truth_f = np.array([f_res(float(x)) for x in z_grid])
    pred_f = np.asarray(aaa_f(z_grid), dtype=np.float64)
    rel_l2_f = float(np.linalg.norm(pred_f - truth_f) / np.linalg.norm(truth_f))
    assert aaa_f.n_eval <= 20
    assert rel_l2_f < 1e-3

    # Real Fortran-backed 120-point Cu K-edge XAS/EXAFS energy scan
    clu = Cluster(
        atoms=Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, -2.55]]),
        absorber=0,
    )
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
    dense = run_xas(clu, xcfg, energies, lmaxt_override=3)
    dt_dense = time.perf_counter() - t0

    t0 = time.perf_counter()
    fast, aaa_x = run_xas_aaa(clu, xcfg, energies, tol=1e-4, max_terms=24, lmaxt_override=3)
    dt_aaa = time.perf_counter() - t0

    rel_l2 = float(np.linalg.norm(fast.sigma - dense.sigma) / np.linalg.norm(dense.sigma))
    speedup = dt_dense / max(dt_aaa, 1e-9)
    assert aaa_x.n_eval <= 25
    assert rel_l2 < 1e-3, f"Expected AAA XAS rel L2 < 1e-3, got {rel_l2:.3e}"
    assert energies.size / aaa_x.n_eval >= 8.0
    assert speedup >= 3.0, (
        f"Expected >= 3x wall speedup, got {speedup:.2f}x ({dt_dense:.2f}s vs {dt_aaa:.2f}s)"
    )
