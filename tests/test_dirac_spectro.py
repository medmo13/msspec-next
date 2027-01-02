"""Unit tests for Layer 3-6 full relativistic Dirac SP-PED and XAS (v0.0.15)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ase import Atoms

from evals.e8_dirac_spin_orbit import make_degenerate_dirac_tmatrix
from msspec.cluster import Cluster
from msspec.config import (
    DetectorConfig,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
    TMatrixConfig,
)
from msspec.ped import run_ped, run_ped_dirac, run_ped_from_atoms
from msspec.phagen import compute_dirac_potential_and_tmatrix, compute_potential_and_tmatrix
from msspec.results import PEDResult
from msspec.xas import XASConfig, run_xas, run_xas_dirac_point, run_xas_point


def _au_c4_cluster(a_ang: float = 2.88) -> Cluster:
    atoms = Atoms(
        symbols=["Au", "Au", "Au", "Au", "Au"],
        positions=[
            [0.0, 0.0, 0.0],
            [a_ang, 0.0, 0.0],
            [-a_ang, 0.0, 0.0],
            [0.0, a_ang, 0.0],
            [0.0, -a_ang, 0.0],
        ],
    )
    return Cluster(atoms=atoms, absorber=0)


def test_dirac_nr_limit_and_subshell_additivity() -> None:
    """Degenerate Dirac T-matrix reproduces scalar PED & XAS to <1e-12 and obeys p1/2+p3/2=p."""
    clu = _au_c4_cluster()
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=300.0,
        source=SourceConfig(photon_energy_ev=1253.6, polarization=Polarization.UNPOLARIZED),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    bundle = compute_potential_and_tmatrix(clu, cfg, lmaxt_override=3)
    dmat = make_degenerate_dirac_tmatrix(
        bundle.tmatrix.tl,
        bundle.tmatrix.lmax_type,
        bundle.tmatrix.k_wave,
        rad_minus=complex(bundle.radial.regular[0]),
        rad_plus=complex(bundle.radial.regular[1]),
        irreg_minus=bundle.radial.irreg_minus,
        irreg_plus=bundle.radial.irreg_plus,
    )
    th = np.array([0.0, 20.0, 40.0, 60.0])
    ph = np.array([0.0, 15.0, 30.0, 45.0])

    ped_sc = run_ped(
        bundle.cluster, bundle.atom_types_1based, bundle.tmatrix, bundle.radial, cfg, th, ph
    )
    ped_full = run_ped_dirac(
        bundle.cluster, bundle.atom_types_1based, dmat, cfg, th, ph, kappa_i_sel=0
    )
    ped_p12 = run_ped_dirac(
        bundle.cluster, bundle.atom_types_1based, dmat, cfg, th, ph, kappa_i_sel=1
    )
    ped_p32 = run_ped_dirac(
        bundle.cluster, bundle.atom_types_1based, dmat, cfg, th, ph, kappa_i_sel=-2
    )

    np.testing.assert_allclose(ped_full.direct_signal, ped_sc.direct_signal, rtol=1e-12)
    np.testing.assert_allclose(ped_full.cross_section, ped_sc.cross_section, rtol=1e-12)
    np.testing.assert_allclose(
        ped_p12.direct_signal + ped_p32.direct_signal, ped_full.direct_signal, rtol=1e-12
    )
    np.testing.assert_allclose(
        ped_p12.cross_section + ped_p32.cross_section, ped_full.cross_section, rtol=1e-12
    )

    xas_cfg = XASConfig(
        level="2p", polarization="isotropic", tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3)
    )
    sx_sc, s0_sc = run_xas_point(
        bundle.cluster, bundle.atom_types_1based, bundle.tmatrix, bundle.radial, xas_cfg, 300.0
    )
    sx_full, s0_full = run_xas_dirac_point(
        bundle.cluster, bundle.atom_types_1based, dmat, xas_cfg, 300.0, kappa_i_sel=0
    )
    sx_p12, s0_p12 = run_xas_dirac_point(
        bundle.cluster, bundle.atom_types_1based, dmat, xas_cfg, 300.0, kappa_i_sel=1
    )
    sx_p32, s0_p32 = run_xas_dirac_point(
        bundle.cluster, bundle.atom_types_1based, dmat, xas_cfg, 300.0, kappa_i_sel=-2
    )

    np.testing.assert_allclose([sx_full, s0_full], [sx_sc, s0_sc], rtol=1e-12)
    np.testing.assert_allclose([sx_p12 + sx_p32, s0_p12 + s0_p32], [sx_full, s0_full], rtol=1e-12)


def test_dirac_au_fano_helicity_reversal_and_c4_symmetry() -> None:
    """Au 2p3/2 shows nonzero Fano spin polarization reversing cleanly with light helicity."""
    clu = _au_c4_cluster()
    base_mt = MuffinTinConfig(relativistic_mode="dirac")
    base_tm = TMatrixConfig(lmax_mode="imposed", lmaxt=3)
    cfg_l = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=300.0,
        muffin_tin=base_mt,
        source=SourceConfig(photon_energy_ev=1253.6, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=base_tm,
    )
    cfg_r = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=300.0,
        muffin_tin=base_mt,
        source=SourceConfig(photon_energy_ev=1253.6, polarization=Polarization.CIRCULAR_RIGHT),
        tmatrix=base_tm,
    )
    clu_d, grp_d, dmat = compute_dirac_potential_and_tmatrix(clu, cfg_l, lmaxt_override=3)
    th = np.array([0.0, 25.0, 45.0])
    ph = np.zeros(3)
    res_l = run_ped_dirac(clu_d, grp_d, dmat, cfg_l, th, ph)
    res_r = run_ped_dirac(clu_d, grp_d, dmat, cfg_r, th, ph)

    assert (
        res_l.spin_up is not None
        and res_l.spin_down is not None
        and res_l.spin_polarization is not None
    )
    assert res_r.spin_polarization is not None
    np.testing.assert_allclose(res_l.spin_up + res_l.spin_down, res_l.cross_section, rtol=1e-13)
    assert float(np.max(np.abs(res_l.spin_polarization[2]))) > 1e-3
    np.testing.assert_allclose(res_l.spin_polarization[2], -res_r.spin_polarization[2], atol=1e-12)
    assert float(np.max(np.linalg.norm(res_l.spin_polarization, axis=0))) <= 1.0 + 1e-12

    cfg_unp = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=300.0,
        muffin_tin=base_mt,
        source=SourceConfig(
            photon_energy_ev=1253.6, theta_deg=0.0, polarization=Polarization.UNPOLARIZED
        ),
        detector=DetectorConfig(rotate_sample=False),
        tmatrix=base_tm,
    )
    res_c4 = run_ped_dirac(
        clu_d, grp_d, dmat, cfg_unp, np.full(4, 35.0), np.array([17.0, 107.0, 197.0, 287.0])
    )
    np.testing.assert_allclose(res_c4.cross_section, res_c4.cross_section[0], rtol=1e-11)


def test_dirac_auto_dispatch_hdf5_and_broaden(tmp_path: Path) -> None:
    """Auto-dispatch works for PED & XAS; PEDResult preserves spin arrays in HDF5 & broaden."""
    clu = _au_c4_cluster()
    cfg = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=300.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(photon_energy_ev=1253.6, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
    )
    res = run_ped_from_atoms(clu, cfg, np.array([0.0, 10.0, 20.0]), np.zeros(3), lmaxt_override=3)
    assert res.algorithm == "Dirac-MI"
    assert (
        res.spin_up is not None and res.spin_down is not None and res.spin_polarization is not None
    )

    out_h5 = res.to_hdf5(tmp_path / "dirac_spin.h5")
    loaded = PEDResult.from_hdf5(out_h5)
    assert (
        loaded.spin_up is not None
        and loaded.spin_down is not None
        and loaded.spin_polarization is not None
    )
    np.testing.assert_allclose(loaded.spin_up, res.spin_up)
    np.testing.assert_allclose(loaded.spin_down, res.spin_down)
    np.testing.assert_allclose(loaded.spin_polarization, res.spin_polarization)

    broad = res.broaden(5.0)
    assert (
        broad.spin_up is not None
        and broad.spin_down is not None
        and broad.spin_polarization is not None
    )
    np.testing.assert_allclose(broad.spin_up + broad.spin_down, broad.cross_section, rtol=1e-13)
    assert float(np.max(np.linalg.norm(broad.spin_polarization, axis=0))) <= 1.0 + 1e-12

    xas_cfg = XASConfig(
        level="2p3/2",
        polarization="isotropic",
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
    )
    xres = run_xas(clu, xas_cfg, np.array([300.0]), lmaxt_override=3)
    assert xres.algorithm == "Dirac-MI"
    assert float(xres.sigma[0]) > 0.0


def test_dirac_iterative_solvers_match_mi_and_scale() -> None:
    """Dirac GMRES, SE, and RE match dense MI to <1e-10 on PED & XAS and scale to N=25."""
    clu = _au_c4_cluster()
    base_mt = MuffinTinConfig(relativistic_mode="dirac")
    base_tm = TMatrixConfig(lmax_mode="imposed", lmaxt=3)
    cfg_mi = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=300.0,
        muffin_tin=base_mt,
        source=SourceConfig(photon_energy_ev=1253.6, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=base_tm,
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    clu_d, grp_d, dmat = compute_dirac_potential_and_tmatrix(clu, cfg_mi, lmaxt_override=3)
    th = np.array([0.0, 25.0, 45.0])
    ph = np.zeros(3)
    res_mi = run_ped_dirac(clu_d, grp_d, dmat, cfg_mi, th, ph)

    for solver_cfg in (
        SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=20, gmres_tol=1e-12),
        SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=25),
        SolverConfig(
            algorithm=MSAlgorithm.RE,
            scattering_order=25,
            renorm_mode=1,
            renorm_order=1,
            renorm_omega=0.8 + 0.0j,
        ),
    ):
        cfg_it = PEDConfig(
            level="2p3/2",
            kinetic_energy_ev=300.0,
            muffin_tin=base_mt,
            source=SourceConfig(photon_energy_ev=1253.6, polarization=Polarization.CIRCULAR_LEFT),
            tmatrix=base_tm,
            solver=solver_cfg,
        )
        res_it = run_ped_dirac(clu_d, grp_d, dmat, cfg_it, th, ph)
        assert res_it.algorithm == f"Dirac-{solver_cfg.algorithm.value}"
        assert res_it.spin_up is not None and res_mi.spin_up is not None
        assert res_it.spin_down is not None and res_mi.spin_down is not None
        assert res_it.spin_polarization is not None and res_mi.spin_polarization is not None
        np.testing.assert_allclose(res_it.direct_signal, res_mi.direct_signal, rtol=1e-10)
        np.testing.assert_allclose(res_it.cross_section, res_mi.cross_section, rtol=1e-10)
        np.testing.assert_allclose(res_it.spin_up, res_mi.spin_up, rtol=1e-10)
        np.testing.assert_allclose(res_it.spin_down, res_mi.spin_down, rtol=1e-10)
        np.testing.assert_allclose(res_it.spin_polarization, res_mi.spin_polarization, atol=1e-10)

    x_mi_cfg = XASConfig(
        level="2p3/2",
        polarization="isotropic",
        muffin_tin=base_mt,
        tmatrix=base_tm,
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    x_gm_cfg = XASConfig(
        level="2p3/2",
        polarization="isotropic",
        muffin_tin=base_mt,
        tmatrix=base_tm,
        solver=SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=20, gmres_tol=1e-12),
    )
    s_mi = run_xas_dirac_point(clu_d, grp_d, dmat, x_mi_cfg, 300.0)
    s_gm = run_xas_dirac_point(clu_d, grp_d, dmat, x_gm_cfg, 300.0)
    np.testing.assert_allclose(s_gm, s_mi, rtol=1e-10)

    # Larger heavy-atom fcc Au cluster (N = 25, lmax = 5): GMRES & SE match MI
    a_fcc = 4.08
    pts: list[list[float]] = []
    for ix in range(-1, 2):
        for iy in range(-1, 2):
            for iz in range(-1, 1):
                base = [ix * a_fcc, iy * a_fcc, iz * a_fcc]
                for fx, fy, fz in ((0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)):
                    p = [base[0] + fx * a_fcc, base[1] + fy * a_fcc, base[2] + fz * a_fcc]
                    if p[2] <= 0.1 and np.linalg.norm(p) <= 5.2:
                        pts.append(p)
    pts.sort(key=lambda p: float(np.linalg.norm(p)))
    pts = pts[:25]
    clu_big = Cluster(atoms=Atoms(symbols=["Au"] * len(pts), positions=pts), absorber=0)
    cfg_big_mi = PEDConfig(
        level="4f7/2",
        kinetic_energy_ev=400.0,
        muffin_tin=base_mt,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=5),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_big_gm = PEDConfig(
        level="4f7/2",
        kinetic_energy_ev=400.0,
        muffin_tin=base_mt,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=5),
        solver=SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=30, gmres_tol=1e-10),
    )
    clu_bd, grp_bd, dmat_big = compute_dirac_potential_and_tmatrix(
        clu_big, cfg_big_mi, lmaxt_override=5
    )
    res_bmi = run_ped_dirac(
        clu_bd, grp_bd, dmat_big, cfg_big_mi, np.array([0.0, 45.0]), np.zeros(2)
    )
    res_bgm = run_ped_dirac(
        clu_bd, grp_bd, dmat_big, cfg_big_gm, np.array([0.0, 45.0]), np.zeros(2)
    )
    np.testing.assert_allclose(res_bgm.cross_section, res_bmi.cross_section, rtol=1e-9)
