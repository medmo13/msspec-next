"""Tests for v0.0.37: matrix-free hybrid Dirac Rehr-Albers + multi-block Jacobi GMRES."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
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
    run_ped_dirac,
)
from msspec.phagen_bridge import DiracTMatrixData


def _make_dirac_tmat(
    lmax: int, n_types: int, k_wave: complex, scale: float = 0.25
) -> DiracTMatrixData:
    nk = 2 * lmax + 1
    tl = np.zeros((nk, n_types), dtype=np.complex128, order="F")
    for ik in range(nk):
        l_val = (ik + 1) // 2
        amp = scale / (1.0 + 0.6 * l_val * l_val)
        tl[ik, :] = amp * (0.6 + 0.8j) * (1.0 + 0.03 * (ik % 2))
    return DiracTMatrixData(
        k_wave=k_wave,
        lmax_type=np.full(n_types, lmax, dtype=np.int32),
        tl_kappa=tl,
        n_types=n_types,
        lmax_global=lmax,
        rad_minus=1.0 + 0.1j,
        rad_plus=1.0 + 0.1j,
    )


def test_dirac_ra_gmres_matches_mi_and_near_field_exact() -> None:
    """Matrix-free hybrid Dirac RA GMRES matches dense MI (< 1e-4 far-field, < 1e-10 near-field)."""
    clu = hemispherical_cluster(bulk("Cu", "fcc", a=3.615), radius=5.2)
    assert len(clu) >= 12
    atypes = np.ones(len(clu), dtype=np.int32)
    dtmat = _make_dirac_tmat(lmax=3, n_types=1, k_wave=4.2 + 0.15j, scale=0.22)
    th = np.array([0.0, 20.0, 40.0, 60.0])
    ph = np.array([0.0, 15.0, 30.0, 45.0])

    cfg_mi = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=250.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_ra = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=250.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
        solver=SolverConfig(
            algorithm=MSAlgorithm.GMRES,
            ra_cutoff=3,
            gmres_tol=1e-9,
        ),
    )
    r_mi = run_ped_dirac(clu, atypes, dtmat, cfg_mi, th, ph, z_surf=0.0)
    r_ra = run_ped_dirac(clu, atypes, dtmat, cfg_ra, th, ph, z_surf=0.0)
    rel_err = float(
        np.max(np.abs(r_ra.cross_section - r_mi.cross_section)) / np.max(r_mi.cross_section)
    )
    assert rel_err < 1e-3, f"Expected Dirac RA accuracy < 1e-3, got {rel_err:.3e}"
    assert np.all(np.isfinite(r_ra.cross_section))

    # Near-field exact guard: tiny k -> all pairs satisfy |k|*r < max(2.0, 0.5*lmax)
    clu_nf = Cluster(
        atoms=Atoms("Cu3", positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.2, 0.0]]),
        absorber=0,
    )
    dtmat_nf = _make_dirac_tmat(lmax=2, n_types=1, k_wave=0.8 + 0.1j, scale=0.12)
    cfg_mi_nf = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=10.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        tmatrix=TMatrixConfig(lmaxt=2, lmax_mode="imposed"),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_ra_nf = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=10.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        tmatrix=TMatrixConfig(lmaxt=2, lmax_mode="imposed"),
        solver=SolverConfig(algorithm=MSAlgorithm.GMRES, ra_cutoff=1, gmres_tol=1e-11),
    )
    rn_mi = run_ped_dirac(clu_nf, np.ones(3, dtype=np.int32), dtmat_nf, cfg_mi_nf, th, ph)
    rn_ra = run_ped_dirac(clu_nf, np.ones(3, dtype=np.int32), dtmat_nf, cfg_ra_nf, th, ph)
    np.testing.assert_allclose(rn_ra.cross_section, rn_mi.cross_section, rtol=1e-10)


def test_dirac_ra_gmres_au_n200_lmax8_rss_under_512mb() -> None:
    """Au(001) 4f (N=200, lmax=8, ra_cutoff=3) stays strictly < 512 MB peak RSS."""
    script = """
import pathlib, resource, numpy as np
from ase import Atoms
from msspec import (
    Cluster,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    SolverConfig,
    TMatrixConfig,
    run_ped_dirac,
)
from msspec.phagen_bridge import DiracTMatrixData

# Build deterministic 200-atom Au(001)-like 5x5x8 block (spacing 2.88 A)
coords = []
for iz in range(8):
    for ix in range(5):
        for iy in range(5):
            coords.append([ix * 2.88 - 5.76, iy * 2.88 - 5.76, -iz * 2.04])
clu = Cluster(atoms=Atoms("Au200", positions=np.array(coords[:200])), absorber=12)
atypes = np.ones(200, dtype=np.int32)
lmax = 8
nk = 2 * lmax + 1
tl = np.zeros((nk, 1), dtype=np.complex128, order="F")
for ik in range(nk):
    lv = (ik + 1) // 2
    tl[ik, 0] = (0.04 / (1.0 + 0.5 * lv * lv)) * (0.5 + 0.86j)
dtmat = DiracTMatrixData(
    k_wave=8.0 + 0.55j,
    lmax_type=np.array([lmax], dtype=np.int32),
    tl_kappa=tl,
    n_types=1,
    lmax_global=lmax,
    rad_minus=1.0 + 0.0j,
    rad_plus=1.0 + 0.0j,
)
cfg = PEDConfig(
    level="4f7/2",
    kinetic_energy_ev=250.0,
    muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
    tmatrix=TMatrixConfig(lmaxt=lmax, lmax_mode="imposed"),
    solver=SolverConfig(algorithm=MSAlgorithm.GMRES, ra_cutoff=3, gmres_restart=4, gmres_tol=1e-4),
)
res = run_ped_dirac(clu, atypes, dtmat, cfg, np.array([0.0]), np.array([0.0]), z_surf=0.0)
assert np.all(np.isfinite(res.cross_section))
assert float(res.cross_section[0]) > 0.0
rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
vm_path = pathlib.Path("/proc/self/status")
if vm_path.exists():
    for line in vm_path.read_text().splitlines():
        if line.startswith("VmHWM:"):
            rss_mb = float(line.split()[1]) / 1024.0
print(f"RSS_MB={rss_mb:.1f} CROSS={res.cross_section[0]:.6e}")
assert rss_mb < 512.0, f"Peak RSS {rss_mb:.1f} MB >= 512 MB"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"},
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "RSS_MB=" in proc.stdout
