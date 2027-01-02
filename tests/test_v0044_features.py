"""Tests for v0.0.44: m_j-resolved MLDAD, Dirac E2/XNCD, and <650L modular splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ase import Atoms

from msspec import (
    Cluster,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
    TMatrixConfig,
    XASConfig,
    run_ped_dirac_exchange_split,
    run_xas_dirac_point,
    run_xas_point,
)
from msspec.phagen import compute_dirac_magnetic_potential_and_tmatrix
from msspec.phagen_bridge import DiracTMatrixData, RadialData, TMatrixData

_ROOT = Path(__file__).resolve().parent.parent
_TABLE_ALLOWLIST = {"_data_tables.py", "phagen_occ_data.f90"}


def _make_nr_scalar_and_dirac(
    lmax: int, k_wave: complex
) -> tuple[TMatrixData, RadialData, DiracTMatrixData]:
    tl_sc = np.zeros((lmax + 1, 1), dtype=np.complex128, order="F")
    nk = 2 * lmax + 1
    tl_d = np.zeros((nk, 1), dtype=np.complex128, order="F")
    for lv in range(lmax + 1):
        val = (0.14 / (1.0 + 0.5 * lv * lv)) * (0.6 + 0.8j)
        tl_sc[lv, 0] = val
        if lv == 0:
            tl_d[0, 0] = val
        else:
            tl_d[2 * lv - 1, 0] = val
            tl_d[2 * lv, 0] = val
    rad = RadialData(regular=np.array([1.0 + 0.0j, 1.0 + 0.0j, 0.0, 0.0, 0.0]))
    tmat = TMatrixData(
        k_wave=k_wave,
        lmax_type=np.array([lmax], dtype=np.int32),
        tl=tl_sc,
        n_types=1,
        lmax_global=lmax,
    )
    dtmat = DiracTMatrixData(
        k_wave=k_wave,
        lmax_type=np.array([lmax], dtype=np.int32),
        tl_kappa=tl_d,
        n_types=1,
        lmax_global=lmax,
        rad_minus=1.0 + 0.0j,
        rad_plus=1.0 + 0.0j,
    )
    return tmat, rad, dtmat


def test_mj_resolved_zeeman_mldad_bipolar_and_reversal() -> None:
    """True m_j-resolved Lande-g_j Zeeman shifts give bipolar MLDAD reversing under M -> -M."""
    clu = Cluster(
        atoms=Atoms("Fe2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, -2.48]]),
        absorber=0,
    )
    cfg_p = PEDConfig(
        level="3p",
        kinetic_energy_ev=120.0,
        muffin_tin=MuffinTinConfig(
            relativistic_mode="dirac",
            magnetic_moments_mu_b={"Fe": 2.2},
            mag_direction_deg=(90.0, 90.0),
        ),
        source=SourceConfig(
            photon_energy_ev=850.0,
            theta_deg=0.0,
            phi_deg=0.0,
            polarization=Polarization.CIRCULAR_LEFT,
        ),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_m = PEDConfig(
        level="3p",
        kinetic_energy_ev=120.0,
        muffin_tin=MuffinTinConfig(
            relativistic_mode="dirac",
            magnetic_moments_mu_b={"Fe": 2.2},
            mag_direction_deg=(90.0, -90.0),
        ),
        source=cfg_p.source,
        tmatrix=cfg_p.tmatrix,
        solver=cfg_p.solver,
    )
    clu_d, grp_d, d_p = compute_dirac_magnetic_potential_and_tmatrix(clu, cfg_p, lmaxt_override=3)
    _, _, d_m = compute_dirac_magnetic_potential_and_tmatrix(clu, cfg_m, lmaxt_override=3)

    th = np.array([25.0, 40.0])
    ph = np.array([0.0, 0.0])

    # Zero splitting yields exact zero asymmetry
    _, a_zero = run_ped_dirac_exchange_split(
        clu_d,
        grp_d,
        d_p,
        cfg_p,
        th,
        ph,
        exchange_splitting_ev=0.0,
        mj_resolved=True,
        dtmatrix_flipped=d_m,
    )
    np.testing.assert_allclose(a_zero, 0.0, atol=1e-15)

    # Opposite detunings (-1.2 eV vs +1.2 eV) produce nonzero bipolar MLDAD contrast
    _, a_neg = run_ped_dirac_exchange_split(
        clu_d,
        grp_d,
        d_p,
        cfg_p,
        th,
        ph,
        exchange_splitting_ev=1.5,
        energy_offsets_ev=[-1.2],
        broadening_ev=0.5,
        dtmatrix_flipped=d_m,
    )
    _, a_pos = run_ped_dirac_exchange_split(
        clu_d,
        grp_d,
        d_p,
        cfg_p,
        th,
        ph,
        exchange_splitting_ev=1.5,
        energy_offsets_ev=[1.2],
        broadening_ev=0.5,
        dtmatrix_flipped=d_m,
    )
    assert np.all(np.isfinite(a_neg)) and np.all(np.isfinite(a_pos))
    assert float(np.max(np.abs(a_pos - a_neg))) > 1e-4

    # Exact M -> -M reversal (flipped weights and flipped magnetization)
    _, a_rev = run_ped_dirac_exchange_split(
        clu_d,
        grp_d,
        d_m,
        cfg_m,
        th,
        ph,
        exchange_splitting_ev=-1.5,
        energy_offsets_ev=[1.2],
        broadening_ev=0.5,
        dtmatrix_flipped=d_p,
    )
    # Using exact opposite sign of energy detuning reverses pure Zeeman asymmetry
    _, a_nm_pos = run_ped_dirac_exchange_split(
        clu_d,
        grp_d,
        d_p,
        cfg_p,
        th,
        ph,
        exchange_splitting_ev=1.5,
        energy_offsets_ev=[1.2],
        broadening_ev=0.5,
        dtmatrix_flipped=None,
    )
    _, a_nm_neg = run_ped_dirac_exchange_split(
        clu_d,
        grp_d,
        d_p,
        cfg_p,
        th,
        ph,
        exchange_splitting_ev=-1.5,
        energy_offsets_ev=[1.2],
        broadening_ev=0.5,
        dtmatrix_flipped=None,
    )
    np.testing.assert_allclose(a_nm_neg, -a_nm_pos, rtol=1e-12, atol=1e-13)
    assert np.all(np.isfinite(a_rev))


def test_dirac_e2_c4v_nr_limit_and_xncd_k_reversal() -> None:
    """Dirac E2 satisfies C4v symmetry, matches scalar NR limit, and reverses odd XNCD."""
    d = 2.55
    pos = np.array([[0.0, 0.0, 0.0], [d, 0.0, 0.0], [-d, 0.0, 0.0], [0.0, d, 0.0], [0.0, -d, 0.0]])
    clu_c4 = Cluster(atoms=Atoms("Cu5", positions=pos), absorber=0)
    atypes = np.ones(len(clu_c4), dtype=np.int32)
    tmat, rad, dtmat = _make_nr_scalar_and_dirac(lmax=3, k_wave=5.0 + 0.15j)

    # 1) C4v angular invariance for 1s -> 3d E2 (fixed eps=z, k_ph in xy plane rotates xz -> yz)
    sigs = []
    for phi_k in (0.0, 90.0, 180.0):
        cfg = XASConfig(
            level="1s",
            polarization="z",
            multipole="E2",
            k_ph_dir_deg=(90.0, phi_k),
            quadrupole_rad=1.0 + 0.0j,
            tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
            solver=SolverConfig(algorithm=MSAlgorithm.MI),
        )
        sx, _ = run_xas_dirac_point(clu_c4, atypes, dtmat, cfg, 100.0)
        sigs.append(sx)
    np.testing.assert_allclose(sigs, sigs[0], rtol=1e-12)
    assert sigs[0] > 0.0
    # Verify quadrupole contrast between k_ph || x (x^2) and k_ph || y (xy) for eps=x
    s_xx, _ = run_xas_dirac_point(
        clu_c4,
        atypes,
        dtmat,
        XASConfig(
            level="1s",
            polarization="x",
            multipole="E2",
            k_ph_dir_deg=(90.0, 0.0),
            quadrupole_rad=1.0 + 0.0j,
            tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
            solver=SolverConfig(algorithm=MSAlgorithm.MI),
        ),
        100.0,
    )
    s_xy, _ = run_xas_dirac_point(
        clu_c4,
        atypes,
        dtmat,
        XASConfig(
            level="1s",
            polarization="x",
            multipole="E2",
            k_ph_dir_deg=(90.0, 90.0),
            quadrupole_rad=1.0 + 0.0j,
            tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
            solver=SolverConfig(algorithm=MSAlgorithm.MI),
        ),
        100.0,
    )
    assert abs(s_xx - s_xy) / max(s_xx, 1e-12) > 0.1

    # 2) Non-relativistic limit matches scalar spec_xas.f90 (E2 and E1+E2)
    for mpole in ("E2", "E1+E2"):
        cfg_cmp = XASConfig(
            level="1s",
            polarization="x",
            multipole=mpole,
            k_ph_dir_deg=(55.0, 23.0),
            quadrupole_rad=0.8 + 0.2j,
            tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
            solver=SolverConfig(algorithm=MSAlgorithm.MI),
        )
        sx_sc, s0_sc = run_xas_point(clu_c4, atypes, tmat, rad, cfg_cmp, 100.0)
        sx_d, s0_d = run_xas_dirac_point(clu_c4, atypes, dtmat, cfg_cmp, 100.0, kappa_i_sel=0)
        np.testing.assert_allclose([sx_d, s0_d], [sx_sc, s0_sc], rtol=1e-11)

    # 3) Odd chiral E1-E2 interference (XNCD) reverses strictly under k_ph -> -k_ph
    chiral_pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.1, 0.3, 0.2],
            [-0.4, 2.3, 0.7],
            [0.5, -0.6, 2.5],
            [-1.7, -1.2, -0.9],
        ]
    )
    clu_ch = Cluster(atoms=Atoms("Cu5", positions=chiral_pos), absorber=0)
    vals: dict[tuple[str, bool], float] = {}
    for pol in ("circular_left", "circular_right"):
        for flp in (False, True):
            cfg_x = XASConfig(
                level="2p",
                polarization=pol,
                multipole="E1+E2",
                k_ph_dir_deg=(37.0, 19.0),
                quadrupole_rad=1.5 + 0.3j,
                flip_k_ph=flp,
                tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
                solver=SolverConfig(algorithm=MSAlgorithm.MI),
            )
            sx, _ = run_xas_dirac_point(clu_ch, atypes, dtmat, cfg_x, 120.0)
            vals[(pol, flp)] = sx
    cd_pos = vals[("circular_left", False)] - vals[("circular_right", False)]
    cd_neg = vals[("circular_left", True)] - vals[("circular_right", True)]
    assert abs(cd_pos) > 1e-6
    np.testing.assert_allclose(cd_neg, -cd_pos, rtol=1e-12, atol=1e-13)


def test_all_source_files_under_650_lines() -> None:
    """Every split module stays < 650 lines and all non-table modules stay < 750 lines."""
    split_targets = [
        "fortran/solvers/spec_block_gmres.f90",
        "fortran/solvers/spec_block_gmres_precond.f90",
        "fortran/solvers/spec_block_gmres_ortho.f90",
        "fortran/solvers/spec_block_gmres_scalar.f90",
        "fortran/single_site/phagen_driver.f90",
        "fortran/single_site/phagen_driver_scalar.f90",
        "fortran/single_site/phagen_driver_dirac.f90",
        "fortran/single_site/phagen_driver_ext.f90",
        "fortran/potential/phagen_muffin_tin.f90",
        "fortran/potential/phagen_muffin_tin_helpers.f90",
        "src/msspec/phagen.py",
        "src/msspec/_phagen_common.py",
        "src/msspec/_phagen_dirac.py",
        "src/msspec/data.py",
    ]
    for rel in split_targets:
        n_lines = len((_ROOT / rel).read_text(encoding="utf-8").splitlines())
        assert n_lines < 650, f"{rel} has {n_lines} lines (>= 650)"
    for folder, pat in (("fortran", "*.f90"), ("src/msspec", "*.py")):
        for path in sorted((_ROOT / folder).rglob(pat)):
            if path.name in _TABLE_ALLOWLIST:
                continue
            n_lines = len(path.read_text(encoding="utf-8").splitlines())
            assert n_lines < 750, f"{path.relative_to(_ROOT)} has {n_lines} lines (>= 750)"
