"""Experimental benchmark validation tests for Au(001), Pt(111) SP-PED & Fe L2,3 XMCD."""

from __future__ import annotations

import numpy as np
from ase import Atoms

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
from msspec.phagen import compute_dirac_potential_and_tmatrix


def _make_au001_subsurface(n_shells: int = 4, a_fcc: float = 4.08) -> Cluster:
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


def _make_pt111_subsurface(n_shells: int = 4, a_fcc: float = 3.924) -> Cluster:
    ex = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)
    ey = np.array([-1.0, 1.0, 0.0]) / np.sqrt(2.0)
    ez = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    rot = np.vstack([ex, ey, ez])
    z_max = a_fcc / np.sqrt(3.0)
    shell_map: dict[float, list[list[float]]] = {}
    for ix in range(-n_shells, n_shells + 1):
        for iy in range(-n_shells, n_shells + 1):
            for iz in range(-n_shells, n_shells + 1):
                base = np.array([ix, iy, iz], dtype=np.float64) * a_fcc
                for fx, fy, fz in (
                    (0.0, 0.0, 0.0),
                    (0.5, 0.5, 0.0),
                    (0.5, 0.0, 0.5),
                    (0.0, 0.5, 0.5),
                ):
                    p_rot = rot @ (base + np.array([fx, fy, fz]) * a_fcc)
                    if p_rot[2] <= z_max + 1e-6:
                        shell_map.setdefault(round(float(np.linalg.norm(p_rot)), 6), []).append(
                            p_rot.tolist()
                        )
    pts: list[list[float]] = []
    for r_key in sorted(shell_map)[:n_shells]:
        pts.extend(sorted(shell_map[r_key], key=lambda p: (abs(p[2]), -p[2], p[0], p[1])))
    return Cluster(atoms=Atoms(symbols=["Pt"] * len(pts), positions=pts), absorber=0)


def _check_subsurface_fano_and_ff(
    cluster: Cluster,
    e_kin_ev: float,
    lmax: int,
    expected_ff_deg: float,
    tol_deg: float = 6.0,
) -> None:
    thetas = np.linspace(0.0, 70.0, 71)
    phis = np.zeros_like(thetas)
    mt = MuffinTinConfig(relativistic_mode="dirac")
    tm = TMatrixConfig(lmax_mode="imposed", lmaxt=lmax)
    solver = SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=6)

    def _cfg(level: str, pol: Polarization) -> PEDConfig:
        return PEDConfig(
            level=level,
            kinetic_energy_ev=e_kin_ev,
            muffin_tin=mt,
            source=SourceConfig(photon_energy_ev=1486.6, polarization=pol),
            tmatrix=tm,
            solver=solver,
        )

    c72_l = _cfg("4f7/2", Polarization.CIRCULAR_LEFT)
    c72_r = _cfg("4f7/2", Polarization.CIRCULAR_RIGHT)
    c52_l = _cfg("4f5/2", Polarization.CIRCULAR_LEFT)
    c_ad, g_ad, dm = compute_dirac_potential_and_tmatrix(cluster, c72_l, lmaxt_override=lmax)

    r72_l = run_ped_dirac(c_ad, g_ad, dm, c72_l, thetas, phis)
    r72_r = run_ped_dirac(c_ad, g_ad, dm, c72_r, thetas, phis)
    r52_l = run_ped_dirac(c_ad, g_ad, dm, c52_l, thetas, phis)
    assert r72_l.spin_polarization is not None
    assert r72_r.spin_polarization is not None
    assert r52_l.spin_polarization is not None

    pz_72_l = r72_l.spin_polarization[2]
    pz_72_r = r72_r.spin_polarization[2]
    pz_52_l = r52_l.spin_polarization[2]

    # Exact helicity reversal symmetry from C4v / C3v mirror plane at phi = 0
    assert float(np.max(np.abs(pz_72_l + pz_72_r))) < 1e-12
    # Opposite-sign Fano spin polarization between 4f7/2 and 4f5/2 near normal emission
    assert float(pz_72_l[0] * pz_52_l[0]) < 0.0
    ratio = float(pz_72_l[0] / pz_52_l[0])
    assert -1.0 < ratio < -0.5

    # Forward-focusing peak aligned with nearest-neighbor interlayer axis
    peak_deg = float(thetas[int(np.argmax(r72_l.cross_section))])
    assert abs(peak_deg - expected_ff_deg) <= tol_deg, (
        f"Expected peak near {expected_ff_deg} deg, got {peak_deg} deg"
    )


def test_au001_subsurface_forward_focusing_and_fano() -> None:
    """Au(001) subsurface 4f peaks near [101] (45.0 deg) with exact Fano symmetry."""
    _check_subsurface_fano_and_ff(_make_au001_subsurface(4), 800.0, 10, 45.0)


def test_pt111_subsurface_forward_focusing_and_fano() -> None:
    """Pt(111) subsurface 4f peaks near [110] (35.26 deg) with exact Fano symmetry."""
    _check_subsurface_fano_and_ff(_make_pt111_subsurface(4), 600.0, 9, 35.26)
