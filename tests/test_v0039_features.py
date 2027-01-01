"""Tests for v0.0.39: build_slab_emitters, frozen-potential fit_structure, and Fe 3p MLDAD."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc100

from msspec import (
    Cluster,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
    TMatrixConfig,
    build_slab_emitters,
    fit_structure,
    run_ped,
    run_ped_dirac_exchange_split,
)
from msspec.phagen import compute_dirac_magnetic_potential_and_tmatrix
from msspec.phagen_bridge import RadialData, TMatrixData


def test_build_slab_emitters_flat_top_imfp_and_dedup() -> None:
    """Slab emitters preserve flat-top hemisphere invariant, dedup sites, and IMFP-weight."""
    slab = fcc100("Cu", size=(2, 2, 4), vacuum=8.0)
    emitters = build_slab_emitters(slab, radius=5.2, max_layers=2, mfp_ang=10.0)
    assert len(emitters) == 2  # 2 inequivalent layers (all 4 sites/layer equivalent)
    weights = np.array([w for _, w in emitters], dtype=np.float64)
    np.testing.assert_allclose(np.sum(weights), 1.0, atol=1e-13)
    assert weights[0] > weights[1]  # top layer carries larger IMFP weight

    for clu, _ in emitters:
        pos = clu.atoms.get_positions()
        z_top = float(np.max(pos[:, 2]))
        d_emit = z_top - float(pos[clu.absorber, 2])
        assert d_emit >= -1e-8
        assert d_emit + 1.5 - 1e-8 <= 5.2
        # Flat-top hemisphere centered on (x_e, y_e, z_top)
        surf_c = np.array([pos[clu.absorber, 0], pos[clu.absorber, 1], z_top])
        assert np.all(pos[:, 2] <= z_top + 1e-6)
        assert np.all(np.linalg.norm(pos - surf_c, axis=1) <= 5.2 + 1e-5)


def test_fit_structure_recovers_bond_length_frozen_tmatrix() -> None:
    """fit_structure recovers a displaced scatterer distance using a frozen T-matrix."""
    true_z = 2.15
    th = np.linspace(0.0, 65.0, 30)
    ph = np.zeros_like(th)

    tl = np.zeros((4, 1), dtype=np.complex128, order="F")
    for lv in range(4):
        tl[lv, 0] = (0.20 / (1.0 + 0.5 * lv * lv)) * (0.6 + 0.8j)
    tmat = TMatrixData(
        k_wave=5.5 + 0.12j,
        lmax_type=np.array([3], dtype=np.int32),
        tl=tl,
        n_types=1,
        lmax_global=3,
    )
    rad = RadialData(regular=np.array([1.0 + 0.1j, 1.0 + 0.1j, 0.0, 0.0, 0.0]))
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=250.0,
        tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )

    def _build(params: np.ndarray) -> Cluster:
        z_top = float(params[0])
        return Cluster(
            atoms=Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, z_top]]),
            absorber=0,
        )

    exp = run_ped(
        _build(np.array([true_z])),
        np.ones(2, dtype=np.int32),
        tmat,
        rad,
        cfg,
        th,
        ph,
    )
    fit = fit_structure(
        _build,
        params0=[2.45],
        exp_x=th,
        exp_y=exp.cross_section,
        config=cfg,
        theta_deg=th,
        phi_deg=ph,
        tmatrix=tmat,
        radial=rad,
        metric="r2",
        bounds=[(1.5, 3.2)],
        maxiter=50,
    )
    assert abs(float(fit.params[0]) - true_z) < 0.05
    assert fit.r_factor < 1e-3
    assert fit.n_eval > 0


def test_fe_3p_mldad_reverses_under_magnetization_flip() -> None:
    """Exchange-split Fe 3p MLDAD asymmetry vanishes at dE=0 and reverses under M -> -M."""
    fe = bulk("Fe", "bcc", a=2.866)
    clu = Cluster(
        atoms=Atoms("Fe2", positions=[[0.0, 0.0, 0.0], fe.cell.array[0] * 0.5 + [0.0, 0.0, 1.43]]),
        absorber=0,
    )
    cfg_p = PEDConfig(
        level="3p3/2",
        kinetic_energy_ev=120.0,
        source=SourceConfig(
            photon_energy_ev=173.0,
            theta_deg=45.0,
            phi_deg=0.0,
            polarization=Polarization.LINEAR_QOZ,
        ),
        muffin_tin=MuffinTinConfig(
            relativistic_mode="dirac",
            b_xc_ev={"Fe": 2.0},
            mag_direction_deg=(90.0, 90.0),
        ),
        tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_m = PEDConfig(
        level="3p3/2",
        kinetic_energy_ev=120.0,
        source=SourceConfig(
            photon_energy_ev=173.0,
            theta_deg=45.0,
            phi_deg=0.0,
            polarization=Polarization.LINEAR_QOZ,
        ),
        muffin_tin=MuffinTinConfig(
            relativistic_mode="dirac",
            b_xc_ev={"Fe": 2.0},
            mag_direction_deg=(90.0, 270.0),
        ),
        tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    clu_p, at_p, dt_p = compute_dirac_magnetic_potential_and_tmatrix(clu, cfg_p)
    clu_m, at_m, dt_m = compute_dirac_magnetic_potential_and_tmatrix(clu, cfg_m)
    th = np.linspace(0.0, 60.0, 13)
    ph = np.zeros_like(th)

    _, asym_zero = run_ped_dirac_exchange_split(
        clu_p,
        at_p,
        dt_p,
        cfg_p,
        th,
        ph,
        exchange_splitting_ev=0.0,
        dtmatrix_flipped=dt_m,
    )
    np.testing.assert_allclose(asym_zero, 0.0, atol=1e-15)

    _, asym_p = run_ped_dirac_exchange_split(
        clu_p,
        at_p,
        dt_p,
        cfg_p,
        th,
        ph,
        exchange_splitting_ev=1.5,
        broadening_ev=0.5,
        dtmatrix_flipped=dt_m,
    )
    _, asym_m = run_ped_dirac_exchange_split(
        clu_m,
        at_m,
        dt_m,
        cfg_m,
        th,
        ph,
        exchange_splitting_ev=1.5,
        broadening_ev=0.5,
        dtmatrix_flipped=dt_p,
    )
    assert np.all(np.isfinite(asym_p))
    assert float(np.max(np.abs(asym_p))) > 1e-4
    np.testing.assert_allclose(asym_p, -asym_m, rtol=1e-12, atol=1e-13)
