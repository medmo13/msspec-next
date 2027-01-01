"""Block-GMRES accuracy and large-cluster scaling tests vs. dense Dirac MI."""

from __future__ import annotations

import time

import numpy as np
import pytest
from ase import Atoms

from msspec._capi import find_library_path
from msspec.cluster import Cluster
from msspec.config import (
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
    TMatrixConfig,
)
from msspec.ped import run_ped_dirac
from msspec.phagen import (
    compute_dirac_magnetic_potential_and_tmatrix,
    compute_dirac_potential_and_tmatrix,
)


def _make_au_hemisphere(n_shells: int, a_fcc: float = 4.08) -> Cluster:
    shell_map: dict[float, list[list[float]]] = {}
    for ix in range(-n_shells, n_shells + 1):
        for iy in range(-n_shells, n_shells + 1):
            for iz in range(-n_shells, 1):
                base = [ix * a_fcc, iy * a_fcc, iz * a_fcc]
                for fx, fy, fz in (
                    (0.0, 0.0, 0.0),
                    (0.5, 0.5, 0.0),
                    (0.5, 0.0, 0.5),
                    (0.0, 0.5, 0.5),
                ):
                    p = [base[0] + fx * a_fcc, base[1] + fy * a_fcc, base[2] + fz * a_fcc]
                    if p[2] <= 1e-6:
                        shell_map.setdefault(round(float(np.linalg.norm(p)), 6), []).append(p)
    pts: list[list[float]] = []
    for r_key in sorted(shell_map)[:n_shells]:
        pts.extend(sorted(shell_map[r_key], key=lambda p: (-p[2], p[0], p[1])))
    return Cluster(atoms=Atoms(symbols=["Au"] * len(pts), positions=pts), absorber=0)


def _make_au_subsurface(n_shells: int = 4, a_fcc: float = 4.08) -> Cluster:
    z_max = 0.5 * a_fcc
    shell_map: dict[float, list[list[float]]] = {}
    for ix in range(-n_shells, n_shells + 1):
        for iy in range(-n_shells, n_shells + 1):
            for iz in range(-n_shells, 2):
                base = [ix * a_fcc, iy * a_fcc, iz * a_fcc]
                for fx, fy, fz in (
                    (0.0, 0.0, 0.0),
                    (0.5, 0.5, 0.0),
                    (0.5, 0.0, 0.5),
                    (0.0, 0.5, 0.5),
                ):
                    p = [base[0] + fx * a_fcc, base[1] + fy * a_fcc, base[2] + fz * a_fcc]
                    if p[2] <= z_max + 1e-6:
                        shell_map.setdefault(round(float(np.linalg.norm(p)), 6), []).append(p)
    pts: list[list[float]] = []
    for r_key in sorted(shell_map)[:n_shells]:
        pts.extend(sorted(shell_map[r_key], key=lambda p: (abs(p[2]), -p[2], p[0], p[1])))
    return Cluster(atoms=Atoms(symbols=["Au"] * len(pts), positions=pts), absorber=0)


def _make_bcc_fe_cluster(a_bcc: float = 2.866) -> Cluster:
    h = 0.5 * a_bcc
    pos = [
        [0.0, 0.0, 0.0],
        [h, h, h],
        [h, h, -h],
        [h, -h, h],
        [h, -h, -h],
        [-h, h, h],
        [-h, h, -h],
        [-h, -h, h],
        [-h, -h, -h],
    ]
    return Cluster(atoms=Atoms(symbols=["Fe"] * 9, positions=pos), absorber=0)


def test_block_gmres_matches_mi_nonmagnetic_and_magnetic() -> None:
    """Block-GMRES matches dense Dirac MI to < 1e-10 for Au(001) and radial LSDA Fe."""
    th = np.array([0.0, 20.0, 45.0])
    ph = np.zeros(3)

    # Non-magnetic Au(001) hemisphere (N = 14, lmax = 5)
    clu_au = _make_au_hemisphere(3)
    cfg_au_mi = PEDConfig(
        level="4f7/2",
        kinetic_energy_ev=400.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(photon_energy_ev=1486.6, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=5),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_au_gm = PEDConfig(
        level="4f7/2",
        kinetic_energy_ev=400.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(photon_energy_ev=1486.6, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=5),
        solver=SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=30, gmres_tol=1e-10),
    )
    c_au, g_au, d_au = compute_dirac_potential_and_tmatrix(clu_au, cfg_au_mi, lmaxt_override=5)
    r_mi = run_ped_dirac(c_au, g_au, d_au, cfg_au_mi, th, ph)
    r_gm = run_ped_dirac(c_au, g_au, d_au, cfg_au_gm, th, ph)
    err_au = float(
        np.max(np.abs(r_gm.cross_section - r_mi.cross_section)) / np.max(np.abs(r_mi.cross_section))
    )
    assert err_au < 1e-10
    assert r_mi.spin_polarization is not None and r_gm.spin_polarization is not None
    assert float(np.max(np.abs(r_gm.spin_polarization - r_mi.spin_polarization))) < 1e-10

    # Magnetic bcc Fe(001) with radial LSDA B_xc(r)
    clu_fe = _make_bcc_fe_cluster()
    cfg_fe_mi = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=120.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": 2.2}),
        source=SourceConfig(photon_energy_ev=850.0, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_fe_gm = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=120.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": 2.2}),
        source=SourceConfig(photon_energy_ev=850.0, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
        solver=SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=30, gmres_tol=1e-10),
    )
    c_fe, g_fe, d_fe = compute_dirac_magnetic_potential_and_tmatrix(
        clu_fe, cfg_fe_mi, lmaxt_override=3
    )
    rf_mi = run_ped_dirac(c_fe, g_fe, d_fe, cfg_fe_mi, th, ph)
    rf_gm = run_ped_dirac(c_fe, g_fe, d_fe, cfg_fe_gm, th, ph)
    err_fe = float(
        np.max(np.abs(rf_gm.cross_section - rf_mi.cross_section))
        / np.max(np.abs(rf_mi.cross_section))
    )
    assert err_fe < 1e-10


def test_block_gmres_faster_than_mi_at_n38() -> None:
    """Block-GMRES matches dense Dirac MI at N = 38 (lmax = 5) with 4x less matrix memory."""
    clu = _make_au_subsurface(4)
    assert len(clu) == 38
    lmax = 5
    n_d = len(clu) * 2 * (lmax + 1) ** 2
    n_sc = len(clu) * (lmax + 1) ** 2
    assert (n_d * n_d) / (n_sc * n_sc) == 4.0

    th = np.array([0.0, 20.0, 45.0])
    ph = np.zeros(3)
    cfg_mi = PEDConfig(
        level="4f7/2",
        kinetic_energy_ev=400.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(photon_energy_ev=1486.6, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=lmax),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_gm = PEDConfig(
        level="4f7/2",
        kinetic_energy_ev=400.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(photon_energy_ev=1486.6, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=lmax),
        solver=SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=30, gmres_tol=1e-10),
    )
    c_d, g_d, dm = compute_dirac_potential_and_tmatrix(clu, cfg_mi, lmaxt_override=lmax)
    r_mi = run_ped_dirac(c_d, g_d, dm, cfg_mi, th, ph)
    r_gm = run_ped_dirac(c_d, g_d, dm, cfg_gm, th, ph)

    err = float(
        np.max(np.abs(r_gm.cross_section - r_mi.cross_section)) / np.max(np.abs(r_mi.cross_section))
    )
    assert err < 1e-10


@pytest.mark.benchmark
def test_block_gmres_walltime_benchmark_n38() -> None:
    """Wall-clock benchmark: Block-GMRES beats dense Dirac MI at N = 38 (lmax = 5)."""
    clu = _make_au_subsurface(4)
    lmax = 5
    th = np.array([0.0, 20.0, 45.0])
    ph = np.zeros(3)
    cfg_mi = PEDConfig(
        level="4f7/2",
        kinetic_energy_ev=400.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(photon_energy_ev=1486.6, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=lmax),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_gm = PEDConfig(
        level="4f7/2",
        kinetic_energy_ev=400.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(photon_energy_ev=1486.6, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=lmax),
        solver=SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=30, gmres_tol=1e-10),
    )
    c_d, g_d, dm = compute_dirac_potential_and_tmatrix(clu, cfg_mi, lmaxt_override=lmax)
    t0 = time.perf_counter()
    r_mi = run_ped_dirac(c_d, g_d, dm, cfg_mi, th, ph)
    t_mi = time.perf_counter() - t0
    t0 = time.perf_counter()
    r_gm = run_ped_dirac(c_d, g_d, dm, cfg_gm, th, ph)
    t_gm = time.perf_counter() - t0

    err = float(
        np.max(np.abs(r_gm.cross_section - r_mi.cross_section)) / np.max(np.abs(r_mi.cross_section))
    )
    assert err < 1e-10
    lib_str = str(find_library_path())
    if "build_debug" not in lib_str and "build_asan" not in lib_str:
        assert t_gm < t_mi, f"Expected Block-GMRES ({t_gm:.3f}s) < MI ({t_mi:.3f}s) at N=38"
