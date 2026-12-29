"""Unit tests for clean-room libspec PED, EIG, HDF5 results, and stereographic plotting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ase import Atoms

from msspec.cluster import Cluster
from msspec.config import (
    DetectorConfig,
    MSAlgorithm,
    MuffinTinConfig,
    ParityMode,
    PEDConfig,
    SolverConfig,
    SourceConfig,
)
from msspec.eig import run_eig
from msspec.ped import run_ped
from msspec.phagen_bridge import RadialData, TMatrixData
from msspec.results import PEDResult
from msspec.rfactor import max_rel_err


def _tiny_system() -> tuple[Cluster, np.ndarray, TMatrixData, RadialData, PEDConfig]:
    atoms = Atoms(
        symbols=["Cu"] * 5,
        positions=[
            [0.0, 0.0, 0.0],
            [2.1, 0.0, 1.8],
            [-2.1, 0.0, 1.8],
            [0.0, 2.1, 1.8],
            [0.0, -2.1, 1.8],
        ],
    )
    clu = Cluster(atoms=atoms, absorber=0, mean_square_vibration=np.zeros(5))
    atypes = np.ones(5, dtype=np.int32)
    tmat = TMatrixData(
        k_wave=10.0 + 0.05j,
        lmax_type=np.array([3], dtype=np.int32),
        tl=np.asfortranarray(
            np.array([[0.25 - 0.1j], [0.15 - 0.15j], [0.08 - 0.08j], [0.03 - 0.03j]])
        ),
        n_types=1,
        lmax_global=3,
    )
    rad = RadialData(regular=np.array([0.02 + 0.001j, 0.05 - 0.002j, 0.0j, 0.0j, 0.0j]))
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=400.0,
        muffin_tin=MuffinTinConfig(interstitial_potential_ev=0.0),
        source=SourceConfig(photon_energy_ev=1253.6, theta_deg=-55.0, phi_deg=0.0),
        detector=DetectorConfig(rotate_sample=True),
        solver=SolverConfig(algorithm=MSAlgorithm.MI, parity_mode=ParityMode.CODATA),
    )
    return clu, atypes, tmat, rad, cfg


def test_ped_mi_vs_sm_and_eig() -> None:
    clu, atypes, tmat, rad, cfg_mi = _tiny_system()
    eig_res = run_eig(clu, atypes, tmat)
    assert 0.0 < eig_res.spectral_radius < 1.0

    th = np.linspace(-60.0, 60.0, 13)
    ph = np.zeros_like(th)
    res_mi = run_ped(clu, atypes, tmat, rad, cfg_mi, th, ph, z_surf=1.8)
    cfg_sm = PEDConfig(
        level="2p",
        kinetic_energy_ev=400.0,
        muffin_tin=cfg_mi.muffin_tin,
        source=cfg_mi.source,
        detector=cfg_mi.detector,
        solver=SolverConfig(algorithm=MSAlgorithm.SM, scattering_order=40),
    )
    res_sm = run_ped(clu, atypes, tmat, rad, cfg_sm, th, ph, z_surf=1.8)
    assert max_rel_err(res_mi.cross_section, res_sm.cross_section) <= 1e-12


def test_ped_hdf5_roundtrip_and_plot(tmp_path: Path) -> None:
    clu, atypes, tmat, rad, cfg = _tiny_system()
    th = np.linspace(-40.0, 40.0, 9)
    ph = np.zeros_like(th)
    res = run_ped(clu, atypes, tmat, rad, cfg, th, ph, z_surf=1.8)

    h5_path = res.to_hdf5(tmp_path / "scan.h5")
    loaded = PEDResult.from_hdf5(h5_path)
    np.testing.assert_array_equal(res.cross_section, loaded.cross_section)
    assert loaded.algorithm == "MI"

    fig_1d = res.plot(tmp_path / "scan_1d.png")
    assert (tmp_path / "scan_1d.png").exists()
    assert fig_1d is not None

    # 2D stereographic plot branch
    th2, ph2 = np.meshgrid([10.0, 30.0, 50.0], [0.0, 90.0, 180.0, 270.0])
    res2 = run_ped(clu, atypes, tmat, rad, cfg, th2.ravel(), ph2.ravel(), z_surf=1.8)
    fig_2d = res2.plot(tmp_path / "scan_2d.png")
    assert (tmp_path / "scan_2d.png").exists()
    assert fig_2d is not None


def test_ped_vint_and_dw_and_unimplemented_algo() -> None:
    clu, atypes, tmat, rad, cfg = _tiny_system()
    th = np.array([30.0, 50.0])
    ph = np.zeros_like(th)
    r0 = run_ped(clu, atypes, tmat, rad, cfg, th, ph, z_surf=1.8)
    cfg_v = PEDConfig(
        level="2p",
        kinetic_energy_ev=400.0,
        muffin_tin=MuffinTinConfig(interstitial_potential_ev=10.0),
        source=cfg.source,
        detector=cfg.detector,
        solver=cfg.solver,
    )
    rv = run_ped(clu, atypes, tmat, rad, cfg_v, th, ph, z_surf=1.8)
    assert not np.allclose(r0.cross_section, rv.cross_section)

    clu_dw = clu.copy()
    clu_dw.mean_square_vibration = np.full(5, 0.01)
    rdw = run_ped(clu_dw, atypes, tmat, rad, cfg, th, ph, z_surf=1.8)
    assert not np.allclose(r0.cross_section, rdw.cross_section)

    cfg_re = PEDConfig(
        level="2p",
        kinetic_energy_ev=400.0,
        muffin_tin=cfg.muffin_tin,
        source=cfg.source,
        detector=cfg.detector,
        solver=SolverConfig(
            algorithm=MSAlgorithm.RE,
            scattering_order=40,
            renorm_mode=1,
            renorm_order=1,
            renorm_omega=0.9,
        ),
    )
    r_re = run_ped(clu, atypes, tmat, rad, cfg_re, th, ph, z_surf=1.8)
    assert max_rel_err(r0.cross_section, r_re.cross_section) <= 1e-10
