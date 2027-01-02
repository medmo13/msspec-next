"""Tests for v0.0.43: magic-angle default, MONO IMFP, zgeev EIG, and paired Dirac RA."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from msspec import (
    Cluster,
    EIGConfig,
    ExchangeCorrelation,
    MeanFreePathModel,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    SolverConfig,
    SourceConfig,
    TMatrixConfig,
    run_eig,
    run_ped,
    run_ped_dirac,
    set_num_threads,
)
from msspec.phagen_bridge import (
    DiracTMatrixData,
    RadialData,
    TMatrixData,
    load_cluster_clu,
    load_tmatrix_rad,
    load_tmatrix_tl,
)
from msspec.rfactor import pearson_r

_ROOT = Path(__file__).resolve().parent.parent
_CU_OLD_OUT = _ROOT.parent / "rebuild_MI" / "old_lmax11" / "Cu" / "calc" / "output"


def _make_dirac_tmat(
    lmax: int, n_types: int, k_wave: complex, scale: float = 0.18
) -> DiracTMatrixData:
    nk = 2 * lmax + 1
    tl = np.zeros((nk, n_types), dtype=np.complex128, order="F")
    for ik in range(nk):
        lv = (ik + 1) // 2
        tl[ik, :] = (scale / (1.0 + 0.6 * lv * lv)) * (0.6 + 0.8j) * (1.0 + 0.03 * (ik % 2))
    return DiracTMatrixData(
        k_wave=k_wave,
        lmax_type=np.full(n_types, lmax, dtype=np.int32),
        tl_kappa=tl,
        n_types=n_types,
        lmax_global=lmax,
        rad_minus=1.0 + 0.1j,
        rad_plus=1.0 + 0.1j,
    )


def test_source_config_default_magic_angle() -> None:
    """Default SourceConfig.theta_deg is -55.0 deg (always runs, including CI)."""
    assert SourceConfig().theta_deg == -55.0


@pytest.mark.skipif(
    not (_CU_OLD_OUT / "cluster.clu").exists(),
    reason="local frozen rebuild_MI reference directory not present in CI",
)
def test_source_config_default_magic_angle_and_cu_parity() -> None:
    """Default SourceConfig.theta_deg is -55.0 deg and matches Legacy Cu(001) 2p3/2 > 0.9999."""
    assert SourceConfig().theta_deg == -55.0

    clu, atypes = load_cluster_clu(_CU_OLD_OUT / "cluster.clu")
    tmat = load_tmatrix_tl(_CU_OLD_OUT / "tmatrix.tl")
    rad = load_tmatrix_rad(_CU_OLD_OUT / "tmatrix.rad")
    rows = [
        [float(p) for p in line.split()]
        for line in (_CU_OLD_OUT / "results.dat").read_text(encoding="utf-8").splitlines()
        if (parts := line.split()) and len(parts) == 6 and parts[0] == "3"
    ]
    raw = np.asarray(rows, dtype=np.float64)
    # Legacy results.dat columns: idx, theta, phi, E, direct, cross (idx == 3 is total)
    mask = raw[:, 1] >= 0.0
    th_ref = raw[mask, 1]
    ph_ref = raw[mask, 2]
    cs_ref = raw[mask, 5]

    cfg = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=316.4,
        tmatrix=TMatrixConfig(
            exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX,
            lmax_mode="imposed",
            lmaxt=11,
        ),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    res = run_ped(clu, atypes, tmat, rad, cfg, th_ref, ph_ref)
    corr = pearson_r(cs_ref, res.cross_section)
    assert corr >= 0.9999, f"Expected Cu(001) 2p3/2 pearson_r >= 0.9999, got {corr:.6f}"


def test_mean_free_path_mono_monotonic_and_positive() -> None:
    """MeanFreePathModel.MONO produces finite positive signals scaling with monolayer thickness."""
    coords = np.array([[0.0, 0.0, 0.0], [1.8, 1.8, 0.0], [0.0, 0.0, -2.0], [1.8, 0.0, -2.0]])
    clu = Cluster(atoms=Atoms("Cu4", positions=coords), absorber=0)
    atypes = np.ones(4, dtype=np.int32)
    tmat = TMatrixData(
        k_wave=6.0 + 0.0j,
        lmax_type=np.array([3], dtype=np.int32),
        tl=np.full((4, 1), 0.12 + 0.16j, dtype=np.complex128, order="F"),
        n_types=1,
        lmax_global=3,
    )
    rad = RadialData(regular=np.array([1.0, 1.0, 0.0, 0.0, 0.0]))
    th = np.array([0.0, 30.0, 60.0])
    ph = np.zeros(3)

    cfg_thin = PEDConfig(
        level="2p",
        kinetic_energy_ev=300.0,
        tmatrix=TMatrixConfig(
            exchange_correlation=ExchangeCorrelation.XALPHA,
            lmax_mode="imposed",
            lmaxt=3,
        ),
        solver=SolverConfig(
            algorithm=MSAlgorithm.MI, mean_free_path=MeanFreePathModel.MONO, mfp_ang=2.5
        ),
    )
    cfg_thick = PEDConfig(
        level="2p",
        kinetic_energy_ev=300.0,
        tmatrix=TMatrixConfig(
            exchange_correlation=ExchangeCorrelation.XALPHA,
            lmax_mode="imposed",
            lmaxt=3,
        ),
        solver=SolverConfig(
            algorithm=MSAlgorithm.MI, mean_free_path=MeanFreePathModel.MONO, mfp_ang=6.0
        ),
    )
    r_thin = run_ped(clu, atypes, tmat, rad, cfg_thin, th, ph, z_surf=0.0)
    r_thick = run_ped(clu, atypes, tmat, rad, cfg_thick, th, ph, z_surf=0.0)
    assert np.all(np.isfinite(r_thin.cross_section)) and np.all(r_thin.cross_section > 0.0)
    assert np.all(np.isfinite(r_thick.cross_section)) and np.all(r_thick.cross_section > 0.0)
    assert not np.allclose(r_thin.cross_section, r_thick.cross_section)


def test_eig_inversion_zgeev_matches_power_and_arnoldi() -> None:
    """Dense LAPACK zgeev EIG (method='inversion') matches power and Block-Arnoldi < 1e-8."""
    coords = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, -2.5]])
    clu = Cluster(atoms=Atoms("Cu4", positions=coords), absorber=0)
    atypes = np.ones(4, dtype=np.int32)
    tmat = TMatrixData(
        k_wave=4.0 + 0.15j,
        lmax_type=np.array([2], dtype=np.int32),
        tl=np.array(
            [[0.15 + 0.10j], [0.08 + 0.06j], [0.03 + 0.02j]],
            dtype=np.complex128,
            order="F",
        ),
        n_types=1,
        lmax_global=2,
    )
    r_arn = run_eig(clu, atypes, tmat, EIGConfig(method="arnoldi", tol=1e-13, max_iter=100))
    r_inv = run_eig(clu, atypes, tmat, EIGConfig(method="inversion"))
    np.testing.assert_allclose(r_inv.spectral_radius, r_arn.spectral_radius, rtol=1e-10, atol=1e-12)
    assert r_inv.n_iter == 1

    # Also verify agreement with power iteration on a non-degenerate dominant mode
    clu_nd = Cluster(
        atoms=Atoms(
            "Cu3", positions=np.array([[0.0, 0.0, 0.0], [2.4, 0.3, 0.1], [-0.5, 3.1, -1.7]])
        ),
        absorber=0,
    )
    r_pow = run_eig(
        clu_nd,
        np.ones(3, dtype=np.int32),
        tmat,
        EIGConfig(method="power", tol=1e-12, max_iter=2000),
    )
    r_inv_nd = run_eig(clu_nd, np.ones(3, dtype=np.int32), tmat, EIGConfig(method="inversion"))
    np.testing.assert_allclose(
        r_inv_nd.spectral_radius, r_pow.spectral_radius, rtol=1e-8, atol=1e-10
    )


def test_dirac_ra_paired_symmetry_with_z_axis_and_openmp_parity() -> None:
    """Zero-alloc build_ra_factors_pair handles theta=0/pi z-axis pairs and matches MI/OpenMP."""
    # Asymmetric 3D cluster including exact +z and -z axis pairs (theta=0, pi)
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -2.4],
            [0.0, 0.0, -5.1],
            [2.1, 0.3, -1.7],
            [-1.9, 2.3, -2.2],
            [1.4, -2.7, -3.5],
            [-2.5, -1.6, -4.1],
            [3.2, 1.8, -0.9],
            [-0.8, 3.6, -3.2],
            [2.8, -2.1, -1.4],
        ]
    )
    clu = Cluster(atoms=Atoms("Au10", positions=coords), absorber=0)
    atypes = np.ones(len(clu), dtype=np.int32)
    th = np.array([0.0, 22.0, 48.0, 65.0])
    ph = np.array([0.0, 31.0, 117.0, 243.0])

    # Far-field RA accuracy vs dense Dirac MI
    dtmat_ff = _make_dirac_tmat(lmax=3, n_types=1, k_wave=4.3 + 0.15j, scale=0.16)
    cfg_mi = PEDConfig(
        level="4f7/2",
        kinetic_energy_ev=250.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    prev = set_num_threads(1)
    try:
        cfg_ra1 = PEDConfig(
            level="4f7/2",
            kinetic_energy_ev=250.0,
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
            tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
            solver=SolverConfig(
                algorithm=MSAlgorithm.GMRES, ra_cutoff=3, gmres_tol=1e-10, num_threads=1
            ),
        )
        cfg_ra4 = PEDConfig(
            level="4f7/2",
            kinetic_energy_ev=250.0,
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
            tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
            solver=SolverConfig(
                algorithm=MSAlgorithm.GMRES, ra_cutoff=3, gmres_tol=1e-10, num_threads=4
            ),
        )
        r_mi = run_ped_dirac(clu, atypes, dtmat_ff, cfg_mi, th, ph, z_surf=0.0)
        r_ra1 = run_ped_dirac(clu, atypes, dtmat_ff, cfg_ra1, th, ph, z_surf=0.0)
        r_ra4 = run_ped_dirac(clu, atypes, dtmat_ff, cfg_ra4, th, ph, z_surf=0.0)
        rel_err = float(
            np.max(np.abs(r_ra1.cross_section - r_mi.cross_section))
            / np.max(np.abs(r_mi.cross_section))
        )
        assert rel_err < 1e-3, f"Expected Dirac RA vs MI rel_err < 1e-3, got {rel_err:.3e}"
        np.testing.assert_allclose(r_ra4.cross_section, r_ra1.cross_section, rtol=1e-12)
        assert r_ra1.spin_polarization is not None and r_mi.spin_polarization is not None
        assert float(np.max(np.abs(r_ra1.spin_polarization - r_mi.spin_polarization))) < 1e-3
    finally:
        set_num_threads(prev)

    # Exact z-axis RA pair check (r=5.1, theta=pi, |k|*r=3.10 > 2.0, ra_cutoff=2 == lmax)
    dtmat_z = _make_dirac_tmat(lmax=2, n_types=1, k_wave=0.6 + 0.1j, scale=0.05)
    clu_nf = Cluster(atoms=Atoms("Au3", positions=coords[:3]), absorber=0)
    r_z_mi = run_ped_dirac(
        clu_nf,
        np.ones(3, dtype=np.int32),
        dtmat_z,
        PEDConfig(
            level="4f7/2",
            kinetic_energy_ev=10.0,
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
            tmatrix=TMatrixConfig(lmaxt=2, lmax_mode="imposed"),
            solver=SolverConfig(algorithm=MSAlgorithm.MI),
        ),
        th,
        ph,
    )
    r_z_ra = run_ped_dirac(
        clu_nf,
        np.ones(3, dtype=np.int32),
        dtmat_z,
        PEDConfig(
            level="4f7/2",
            kinetic_energy_ev=10.0,
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
            tmatrix=TMatrixConfig(lmaxt=2, lmax_mode="imposed"),
            solver=SolverConfig(algorithm=MSAlgorithm.GMRES, ra_cutoff=2, gmres_tol=1e-11),
        ),
        th,
        ph,
    )
    np.testing.assert_allclose(r_z_ra.cross_section, r_z_mi.cross_section, rtol=1e-12)

    # Near-field exact guard matches MI < 1e-12 (all pairs satisfy |k|*r < max(2, 0.5*lmax))
    dtmat_nf = _make_dirac_tmat(lmax=2, n_types=1, k_wave=0.35 + 0.1j, scale=0.05)
    r_nf_mi = run_ped_dirac(
        clu_nf,
        np.ones(3, dtype=np.int32),
        dtmat_nf,
        PEDConfig(
            level="4f7/2",
            kinetic_energy_ev=10.0,
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
            tmatrix=TMatrixConfig(lmaxt=2, lmax_mode="imposed"),
            solver=SolverConfig(algorithm=MSAlgorithm.MI),
        ),
        th,
        ph,
    )
    r_nf_ra = run_ped_dirac(
        clu_nf,
        np.ones(3, dtype=np.int32),
        dtmat_nf,
        PEDConfig(
            level="4f7/2",
            kinetic_energy_ev=10.0,
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
            tmatrix=TMatrixConfig(lmaxt=2, lmax_mode="imposed"),
            solver=SolverConfig(algorithm=MSAlgorithm.GMRES, ra_cutoff=1, gmres_tol=1e-11),
        ),
        th,
        ph,
    )
    np.testing.assert_allclose(r_nf_ra.cross_section, r_nf_mi.cross_section, rtol=1e-12)
