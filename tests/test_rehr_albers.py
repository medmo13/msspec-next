"""Unit tests for the matrix-free Rehr-Albers separable propagator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from msspec.cluster import hemispherical_cluster
from msspec.config import (
    DetectorConfig,
    MSAlgorithm,
    ParityMode,
    PEDConfig,
    SolverConfig,
    SourceConfig,
)
from msspec.ped import run_ped
from msspec.phagen_bridge import (
    RadialData,
    TMatrixData,
    load_cluster_clu,
    load_tmatrix_rad,
    load_tmatrix_tl,
)
from msspec.rfactor import l2_rel_err, pearson_r

ORACLE_MGO = Path(__file__).resolve().parents[2] / "rebuild_MI" / "old_lmax11" / "MgO"


@pytest.mark.skipif(not ORACLE_MGO.exists(), reason="local rebuild_MI MgO oracle not present")
def test_ra_monotonic_convergence_to_mi_on_mgo() -> None:
    clu, atypes = load_cluster_clu(ORACLE_MGO / "calc/output/cluster.clu", absorber_idx=0, uj2=0.0)
    tmat = load_tmatrix_tl(ORACLE_MGO / "calc/output/tmatrix.tl")
    rad = load_tmatrix_rad(ORACLE_MGO / "calc/output/tmatrix.rad")
    old = np.asarray(
        [
            [float(x) for x in ln.split()[1:6]]
            for ln in (ORACLE_MGO / "calc/output/results.dat").read_text().splitlines()
            if len(ln.split()) == 6 and ln.split()[0] == "3"
        ],
        dtype=np.float64,
    )
    th, ph, ke = old[::5, 0], old[::5, 1], float(old[0, 2])
    z_surf = float(np.max(clu.atoms.positions[:, 2]))

    def _cfg(algo: MSAlgorithm, ra: int = 0, n_scat: int = 20, renorm_mode: int = 0) -> PEDConfig:
        return PEDConfig(
            level="2p",
            kinetic_energy_ev=ke,
            source=SourceConfig(photon_energy_ev=1253.6, theta_deg=-55.0, phi_deg=0.0),
            detector=DetectorConfig(rotate_sample=True),
            solver=SolverConfig(
                algorithm=algo,
                scattering_order=n_scat,
                ra_cutoff=ra,
                renorm_mode=renorm_mode,
                renorm_order=1,
                parity_mode=ParityMode.LEGACY_COMPAT,
            ),
        )

    res_mi = run_ped(clu, atypes, tmat, rad, _cfg(MSAlgorithm.MI), th, ph, z_surf=z_surf)
    res_se0 = run_ped(clu, atypes, tmat, rad, _cfg(MSAlgorithm.SE, ra=0), th, ph, z_surf=z_surf)
    assert l2_rel_err(res_mi.cross_section, res_se0.cross_section) < 1e-5

    errs: list[float] = []
    for ra in (1, 2, 3, 4, 6):
        res_ra = run_ped(clu, atypes, tmat, rad, _cfg(MSAlgorithm.SE, ra=ra), th, ph, z_surf=z_surf)
        err = l2_rel_err(res_mi.cross_section, res_ra.cross_section)
        errs.append(err)
        assert np.all(np.isfinite(res_ra.cross_section))
        assert np.all(res_ra.cross_section > 0.0)
    # Strictly decreasing error with RA order
    for a, b in zip(errs, errs[1:], strict=False):
        assert b < a
    assert errs[-1] < 1e-4

    # RE + RA agrees closely with SE + RA(4) at sufficient order
    res_re = run_ped(
        clu,
        atypes,
        tmat,
        rad,
        _cfg(MSAlgorithm.RE, ra=4, n_scat=12, renorm_mode=1),
        th,
        ph,
        z_surf=z_surf,
    )
    assert pearson_r(res_mi.cross_section, res_re.cross_section) > 0.999


def test_ra_matrix_free_large_cluster() -> None:
    mgo = bulk("MgO", "rocksalt", a=4.212, cubic=True)
    clu = hemispherical_cluster(mgo, planes=5, radius=6.4)
    assert len(clu) >= 50
    atypes = np.ones(len(clu), dtype=np.int32)
    lmax = 15
    ls = np.arange(lmax + 1, dtype=np.float64)
    tl_col = 0.22 * np.exp(-0.18 * ls) * (1.0 - 0.5j)
    tmat = TMatrixData(
        k_wave=17.76 + 0.05j,
        lmax_type=np.array([lmax], dtype=np.int32),
        tl=np.asfortranarray(tl_col[:, None], dtype=np.complex128),
        n_types=1,
        lmax_global=lmax,
    )
    rad = RadialData(regular=np.array([0.004 + 0.0002j, 0.004 - 0.0001j, 0j, 0j, 0j]))
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=1199.32,
        solver=SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=3, ra_cutoff=2),
    )
    res = run_ped(clu, atypes, tmat, rad, cfg, np.array([0.0, 35.0]), np.array([0.0, 0.0]))
    assert np.all(np.isfinite(res.cross_section))
    assert np.all(res.cross_section > 0.0)
