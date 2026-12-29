"""Unit tests for unified SE/RE, general CE, and parallel parameter sweeps."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from msspec.cluster import Cluster
from msspec.config import (
    MSAlgorithm,
    PEDConfig,
    SolverConfig,
)
from msspec.ped import run_ped
from msspec.phagen_bridge import RadialData, TMatrixData
from msspec.rfactor import max_rel_err
from msspec.sweep import Sweep, run_sweep


def _small_sys() -> tuple[Cluster, np.ndarray, TMatrixData, RadialData]:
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
    return clu, atypes, tmat, rad


def test_all_five_solvers_agree() -> None:
    clu, atypes, tmat, rad = _small_sys()
    th = np.array([0.0, 30.0, 60.0])
    ph = np.zeros_like(th)

    r_mi = run_ped(
        clu,
        atypes,
        tmat,
        rad,
        PEDConfig(
            level="2p", kinetic_energy_ev=400.0, solver=SolverConfig(algorithm=MSAlgorithm.MI)
        ),
        th,
        ph,
        z_surf=1.8,
    )
    r_se = run_ped(
        clu,
        atypes,
        tmat,
        rad,
        PEDConfig(
            level="2p",
            kinetic_energy_ev=400.0,
            solver=SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=40),
        ),
        th,
        ph,
        z_surf=1.8,
    )
    assert max_rel_err(r_mi.cross_section, r_se.cross_section) <= 1e-12

    for mode in (1, 2, 3, 4, 5):
        r_re = run_ped(
            clu,
            atypes,
            tmat,
            rad,
            PEDConfig(
                level="2p",
                kinetic_energy_ev=400.0,
                solver=SolverConfig(
                    algorithm=MSAlgorithm.RE,
                    scattering_order=40,
                    renorm_mode=mode,
                    renorm_order=1,
                    renorm_omega=0.85,
                ),
            ),
            th,
            ph,
            z_surf=1.8,
        )
        assert np.all(np.isfinite(r_re.cross_section))
        if mode in (1, 2):
            assert max_rel_err(r_mi.cross_section, r_re.cross_section) <= 1e-9

    r_ce5 = run_ped(
        clu,
        atypes,
        tmat,
        rad,
        PEDConfig(
            level="2p",
            kinetic_energy_ev=400.0,
            solver=SolverConfig(algorithm=MSAlgorithm.CE, ce_group_size=5),
        ),
        th,
        ph,
        z_surf=1.8,
    )
    assert max_rel_err(r_mi.cross_section, r_ce5.cross_section) <= 1e-13

    r_ce2 = run_ped(
        clu,
        atypes,
        tmat,
        rad,
        PEDConfig(
            level="2p",
            kinetic_energy_ev=400.0,
            solver=SolverConfig(algorithm=MSAlgorithm.CE, ce_group_size=2),
        ),
        th,
        ph,
        z_surf=1.8,
    )
    assert np.all(np.isfinite(r_ce2.cross_section))


def _square(x: int) -> int:
    return x * x


def test_parallel_sweep() -> None:
    s = Sweep(name="n", values=(1, 2, 3, 4))
    assert len(s) == 4
    assert run_sweep(_square, [1, 2, 3, 4], max_workers=2) == [1, 4, 9, 16]
    assert run_sweep(_square, [], max_workers=2) == []
