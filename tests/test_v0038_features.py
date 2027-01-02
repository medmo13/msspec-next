"""Tests for v0.0.38: thread-safety, OpenMP Level-A/B parallelism, and set_num_threads."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from msspec import (
    Cluster,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    SolverConfig,
    TMatrixConfig,
    hemispherical_cluster,
    run_ped,
    run_ped_dirac,
    set_num_threads,
)
from msspec.phagen_bridge import DiracTMatrixData, RadialData, TMatrixData


def _make_scalar_tmat(lmax: int, k_wave: complex, scale: float = 0.20) -> TMatrixData:
    tl = np.zeros((lmax + 1, 1), dtype=np.complex128, order="F")
    for lv in range(lmax + 1):
        tl[lv, 0] = (scale / (1.0 + 0.5 * lv * lv)) * (0.6 + 0.8j)
    return TMatrixData(
        k_wave=k_wave,
        lmax_type=np.array([lmax], dtype=np.int32),
        tl=tl,
        n_types=1,
        lmax_global=lmax,
    )


def _make_dirac_tmat(lmax: int, k_wave: complex, scale: float = 0.20) -> DiracTMatrixData:
    nk = 2 * lmax + 1
    tl = np.zeros((nk, 1), dtype=np.complex128, order="F")
    for ik in range(nk):
        lv = (ik + 1) // 2
        tl[ik, 0] = (scale / (1.0 + 0.6 * lv * lv)) * (0.6 + 0.8j) * (1.0 + 0.03 * (ik % 2))
    return DiracTMatrixData(
        k_wave=k_wave,
        lmax_type=np.array([lmax], dtype=np.int32),
        tl_kappa=tl,
        n_types=1,
        lmax_global=lmax,
        rad_minus=1.0 + 0.1j,
        rad_plus=1.0 + 0.1j,
    )


def test_openmp_parity_scalar_dirac_and_ra_gmres() -> None:
    """1 vs 4 OpenMP threads agree < 1e-13 across scalar PED, Dirac PED, and Dirac RA GMRES."""
    clu = hemispherical_cluster(bulk("Cu", "fcc", a=3.615), radius=5.2)
    atypes = np.ones(len(clu), dtype=np.int32)
    th = np.linspace(0.0, 70.0, 48)
    ph = np.linspace(0.0, 180.0, 48)

    tmat = _make_scalar_tmat(lmax=3, k_wave=4.5 + 0.12j)
    dtmat = _make_dirac_tmat(lmax=3, k_wave=4.5 + 0.12j)

    prev = set_num_threads(1)
    try:
        # Scalar PED (Level-A angle loop >= 32 + propagator OpenMP)
        rad = RadialData(regular=np.array([1.0 + 0.1j, 1.0 + 0.1j, 0.0, 0.0, 0.0]))
        r_s1 = run_ped(
            clu,
            atypes,
            tmat,
            rad,
            PEDConfig(
                level="2p",
                kinetic_energy_ev=250.0,
                tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
                solver=SolverConfig(algorithm=MSAlgorithm.MI, num_threads=1),
            ),
            th,
            ph,
        )
        r_s4 = run_ped(
            clu,
            atypes,
            tmat,
            rad,
            PEDConfig(
                level="2p",
                kinetic_energy_ev=250.0,
                tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
                solver=SolverConfig(algorithm=MSAlgorithm.MI, num_threads=4),
            ),
            th,
            ph,
        )
        np.testing.assert_allclose(r_s4.cross_section, r_s1.cross_section, rtol=1e-13)
        np.testing.assert_allclose(r_s4.direct_signal, r_s1.direct_signal, rtol=1e-13)

        # Dirac PED (Level-A angle loop >= 32)
        r_d1 = run_ped_dirac(
            clu,
            atypes,
            dtmat,
            PEDConfig(
                level="2p3/2",
                kinetic_energy_ev=250.0,
                muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
                tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
                solver=SolverConfig(algorithm=MSAlgorithm.MI, num_threads=1),
            ),
            th,
            ph,
        )
        r_d4 = run_ped_dirac(
            clu,
            atypes,
            dtmat,
            PEDConfig(
                level="2p3/2",
                kinetic_energy_ev=250.0,
                muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
                tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
                solver=SolverConfig(algorithm=MSAlgorithm.MI, num_threads=4),
            ),
            th,
            ph,
        )
        np.testing.assert_allclose(r_d4.cross_section, r_d1.cross_section, rtol=1e-13)
        assert r_d4.spin_polarization is not None and r_d1.spin_polarization is not None
        np.testing.assert_allclose(
            r_d4.spin_polarization, r_d1.spin_polarization, rtol=1e-13, atol=1e-14
        )

        # Dirac matrix-free RA GMRES (Level-B pair loop OpenMP)
        r_ra1 = run_ped_dirac(
            clu,
            atypes,
            dtmat,
            PEDConfig(
                level="2p3/2",
                kinetic_energy_ev=250.0,
                muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
                tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
                solver=SolverConfig(
                    algorithm=MSAlgorithm.GMRES,
                    ra_cutoff=3,
                    gmres_tol=1e-9,
                    num_threads=1,
                ),
            ),
            th,
            ph,
        )
        r_ra4 = run_ped_dirac(
            clu,
            atypes,
            dtmat,
            PEDConfig(
                level="2p3/2",
                kinetic_energy_ev=250.0,
                muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
                tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
                solver=SolverConfig(
                    algorithm=MSAlgorithm.GMRES,
                    ra_cutoff=3,
                    gmres_tol=1e-9,
                    num_threads=4,
                ),
            ),
            th,
            ph,
        )
        np.testing.assert_allclose(r_ra4.cross_section, r_ra1.cross_section, rtol=1e-12)
        # Verify global set_num_threads restores cleanly
        assert set_num_threads(0) >= 1
    finally:
        set_num_threads(prev)


def test_openmp_ra_dirac_parity_and_thread_restore() -> None:
    """Level-B OpenMP gives deterministic parity and restores previous thread count."""
    coords = [
        [ix * 2.88 - 4.32, iy * 2.88 - 4.32, -iz * 2.04]
        for iz in range(4)
        for ix in range(4)
        for iy in range(4)
    ]
    clu = Cluster(atoms=Atoms("Au64", positions=np.array(coords)), absorber=6)
    atypes = np.ones(64, dtype=np.int32)
    dtmat = _make_dirac_tmat(lmax=6, k_wave=7.0 + 0.35j, scale=0.06)
    th = np.array([0.0])
    ph = np.array([0.0])

    prev = set_num_threads(1)
    try:
        cfg1 = PEDConfig(
            level="4f7/2",
            kinetic_energy_ev=250.0,
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
            tmatrix=TMatrixConfig(lmaxt=6, lmax_mode="imposed"),
            solver=SolverConfig(
                algorithm=MSAlgorithm.GMRES,
                ra_cutoff=3,
                gmres_restart=4,
                gmres_tol=1e-4,
                num_threads=1,
            ),
        )
        cfg4 = PEDConfig(
            level="4f7/2",
            kinetic_energy_ev=250.0,
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
            tmatrix=TMatrixConfig(lmaxt=6, lmax_mode="imposed"),
            solver=SolverConfig(
                algorithm=MSAlgorithm.GMRES,
                ra_cutoff=3,
                gmres_restart=4,
                gmres_tol=1e-4,
                num_threads=4,
            ),
        )
        r1 = run_ped_dirac(clu, atypes, dtmat, cfg1, th, ph, z_surf=0.0)
        r4 = run_ped_dirac(clu, atypes, dtmat, cfg4, th, ph, z_surf=0.0)
        np.testing.assert_allclose(r4.cross_section, r1.cross_section, rtol=1e-10)
        # Ensure SolverConfig.num_threads restored previous thread count (1)
        assert set_num_threads(0) == 1
    finally:
        set_num_threads(prev)


@pytest.mark.benchmark
def test_openmp_ra_dirac_scaling_benchmark() -> None:
    """Level-B OpenMP wall-clock speedup check on matrix-free Dirac RA GMRES."""
    coords = [
        [ix * 2.88 - 4.32, iy * 2.88 - 4.32, -iz * 2.04]
        for iz in range(4)
        for ix in range(4)
        for iy in range(4)
    ]
    clu = Cluster(atoms=Atoms("Au64", positions=np.array(coords)), absorber=6)
    atypes = np.ones(64, dtype=np.int32)
    dtmat = _make_dirac_tmat(lmax=6, k_wave=7.0 + 0.35j, scale=0.06)
    th = np.array([0.0])
    ph = np.array([0.0])

    prev = set_num_threads(1)
    try:
        cfg1 = PEDConfig(
            level="4f7/2",
            kinetic_energy_ev=250.0,
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
            tmatrix=TMatrixConfig(lmaxt=6, lmax_mode="imposed"),
            solver=SolverConfig(
                algorithm=MSAlgorithm.GMRES,
                ra_cutoff=3,
                gmres_restart=4,
                gmres_tol=1e-4,
                num_threads=1,
            ),
        )
        cfg4 = PEDConfig(
            level="4f7/2",
            kinetic_energy_ev=250.0,
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
            tmatrix=TMatrixConfig(lmaxt=6, lmax_mode="imposed"),
            solver=SolverConfig(
                algorithm=MSAlgorithm.GMRES,
                ra_cutoff=3,
                gmres_restart=4,
                gmres_tol=1e-4,
                num_threads=4,
            ),
        )
        t0 = time.perf_counter()
        _ = run_ped_dirac(clu, atypes, dtmat, cfg1, th, ph, z_surf=0.0)
        dt1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = run_ped_dirac(clu, atypes, dtmat, cfg4, th, ph, z_surf=0.0)
        dt4 = time.perf_counter() - t0
        if (os.cpu_count() or 1) >= 4 and dt1 > 0.2:
            assert dt4 < dt1, f"Expected OpenMP speedup (1t={dt1:.3f}s vs 4t={dt4:.3f}s)"
    finally:
        set_num_threads(prev)
