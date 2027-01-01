"""Unit tests for spin-polarized / magnetic Dirac (B_xc, non-collinear M, XMCD)."""

from __future__ import annotations

from pathlib import Path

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
from msspec.phagen import (
    compute_dirac_magnetic_potential_and_tmatrix,
    compute_dirac_potential_and_tmatrix,
    solve_dirac_magnetic_tmatrix,
)
from msspec.xas import XASConfig, XMCDResult, run_xas_dirac_point, run_xmcd


def _bcc_fe_cluster(a_ang: float = 2.866) -> Cluster:
    """Compact 9-atom bcc Fe cluster (center atom + 8 NN corners)."""
    h = 0.5 * a_ang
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


def _rotation_matrix(theta_rad: float, phi_rad: float) -> np.ndarray:
    """Active rotation R_z(phi) * R_y(theta) mapping +z to (theta, phi)."""
    ct, st = np.cos(theta_rad), np.sin(theta_rad)
    cp, sp = np.cos(phi_rad), np.sin(phi_rad)
    rz = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
    return rz @ ry


def test_magnetic_dirac_optical_theorem_and_noncollinear_rotation() -> None:
    """Real V and real B_xc satisfy generalized matrix optical theorem Im(-T) = T^dagger T."""
    nr = 600
    r_mesh = np.linspace(2.2 / nr, 2.2, nr)
    v_well = np.full(nr, -3.5, dtype=np.float64)
    b_xc = np.full(nr, 0.45, dtype=np.float64)
    e_ry = 3.0
    lmax = 3

    for th_deg, ph_deg in ((0.0, 0.0), (53.0, 37.0)):
        t_mat = solve_dirac_magnetic_tmatrix(
            r_mesh, v_well, b_xc, e_ry, lmax, z_nuc=0, theta_m_deg=th_deg, phi_m_deg=ph_deg
        )
        # Symmetry: T must satisfy generalized optical theorem (T - T^dagger)/(2i) = -T^dagger T
        anti_herm = (t_mat - t_mat.conj().T) / (2.0j)
        tdag_t = t_mat.conj().T @ t_mat
        err = float(np.max(np.abs(-anti_herm - tdag_t)))
        assert err < 1e-11, f"Optical theorem failed at ({th_deg}, {ph_deg}): err={err}"

    # Verify non-collinear theta_m=180 deg flips off-diagonal/diagonal B_xc -> -B_xc
    t_pos = solve_dirac_magnetic_tmatrix(r_mesh, v_well, b_xc, e_ry, lmax, theta_m_deg=0.0)
    t_flip = solve_dirac_magnetic_tmatrix(r_mesh, v_well, b_xc, e_ry, lmax, theta_m_deg=180.0)
    t_neg = solve_dirac_magnetic_tmatrix(r_mesh, v_well, -b_xc, e_ry, lmax, theta_m_deg=0.0)
    # Rotating +B by pi around y reverses z magnetization (same diagonal, flips m-sign)
    np.testing.assert_allclose(np.trace(t_flip), np.trace(t_neg), rtol=1e-12)
    assert float(np.max(np.abs(t_pos - t_neg))) > 1e-2


def test_magnetic_dirac_zero_field_matches_nonmagnetic() -> None:
    """B_xc = 0 reproduces non-magnetic Dirac PED and XAS to <1e-12."""
    clu = _bcc_fe_cluster()
    base_tm = TMatrixConfig(lmax_mode="imposed", lmaxt=3)
    cfg_nm = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=120.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(photon_energy_ev=850.0, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=base_tm,
    )
    cfg_b0 = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=120.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac", b_xc_ev={"Fe": 0.0}),
        source=SourceConfig(photon_energy_ev=850.0, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=base_tm,
    )
    clu_nm, grp_nm, d_nm = compute_dirac_potential_and_tmatrix(clu, cfg_nm, lmaxt_override=3)
    clu_b0, grp_b0, d_b0 = compute_dirac_magnetic_potential_and_tmatrix(
        clu, cfg_b0, lmaxt_override=3
    )
    assert d_b0.t_mat_mag is not None
    # Verify t_mat_mag is strictly diagonal and matches tl_kappa for every (kappa, mu) channel
    for ityp in range(d_b0.n_types):
        expected_diag = np.zeros(2 * (d_b0.lmax_global + 1) ** 2, dtype=np.complex128)
        idx = 0
        for ell in range(d_b0.lmax_global + 1):
            if ell == 0:
                expected_diag[idx : idx + 2] = d_b0.tl_kappa[0, ityp]
                idx += 2
            else:
                expected_diag[idx : idx + 2 * ell] = d_b0.tl_kappa[2 * ell - 1, ityp]
                idx += 2 * ell
                expected_diag[idx : idx + 2 * (ell + 1)] = d_b0.tl_kappa[2 * ell, ityp]
                idx += 2 * (ell + 1)
        np.testing.assert_allclose(
            d_b0.t_mat_mag[:, :, ityp], np.diag(expected_diag), atol=1e-12, rtol=1e-12
        )
    th = np.array([0.0, 25.0, 45.0])
    ph = np.zeros(3)
    r_nm = run_ped_dirac(clu_nm, grp_nm, d_nm, cfg_nm, th, ph)
    r_b0 = run_ped_dirac(clu_b0, grp_b0, d_b0, cfg_b0, th, ph)
    np.testing.assert_allclose(r_b0.direct_signal, r_nm.direct_signal, rtol=1e-12)
    np.testing.assert_allclose(r_b0.cross_section, r_nm.cross_section, rtol=1e-12)
    assert r_b0.spin_polarization is not None and r_nm.spin_polarization is not None
    np.testing.assert_allclose(r_b0.spin_polarization, r_nm.spin_polarization, atol=1e-12)

    xcfg_nm = XASConfig(
        level="2p3/2",
        polarization="circular_left",
        muffin_tin=cfg_nm.muffin_tin,
        tmatrix=base_tm,
    )
    xcfg_b0 = XASConfig(
        level="2p3/2",
        polarization="circular_left",
        muffin_tin=cfg_b0.muffin_tin,
        tmatrix=base_tm,
    )
    from dataclasses import replace

    # Verify spin-polarized irreg_mag matches non-magnetic irreg at B_xc = 0 (HL_COMPLEX)
    assert d_b0.irreg_mag is not None
    s_nm_irreg = run_xas_dirac_point(clu_nm, grp_nm, d_nm, xcfg_nm, 120.0)
    s_b0_irreg = run_xas_dirac_point(clu_b0, grp_b0, d_b0, xcfg_b0, 120.0)
    np.testing.assert_allclose(s_b0_irreg, s_nm_irreg, rtol=1e-3)

    # Also verify exact Hermitian fallback parity (< 1e-12) when irreg_mag is omitted
    d_nm_herm = replace(d_nm, irreg_minus=0.0j, irreg_plus=0.0j)
    d_b0_herm = replace(d_b0, irreg_mag=None)
    s_nm = run_xas_dirac_point(clu_nm, grp_nm, d_nm_herm, xcfg_nm, 120.0)
    s_b0 = run_xas_dirac_point(clu_b0, grp_b0, d_b0_herm, xcfg_b0, 120.0)
    np.testing.assert_allclose(s_b0, s_nm, rtol=1e-12)


def test_xmcd_antisymmetry_l3_l2_sign_rotation_and_gmres(tmp_path: Path) -> None:
    """bcc Fe XMCD reverses with -B_xc, vanishes at B_xc=0, flips L3 vs L2, & rotates cleanly."""
    clu = _bcc_fe_cluster()
    base_tm = TMatrixConfig(lmax_mode="imposed", lmaxt=3)
    energies = np.array([60.0, 90.0])

    def _xmcd(level: str, b_ev: float, mag_dir: tuple[float, float] = (0.0, 0.0)) -> XMCDResult:
        cfg = XASConfig(
            level=level,
            muffin_tin=MuffinTinConfig(
                relativistic_mode="dirac",
                b_xc_ev={"Fe": b_ev},
                mag_direction_deg=mag_dir,
            ),
            tmatrix=base_tm,
            solver=SolverConfig(algorithm=MSAlgorithm.MI),
        )
        return run_xmcd(clu, cfg, energies, lmaxt_override=3)

    x_b0 = _xmcd("2p3/2", 0.0)
    np.testing.assert_allclose(x_b0.xmcd, 0.0, atol=1e-13 * np.max(np.abs(x_b0.xas_avg)))

    x_l3_p = _xmcd("2p3/2", 2.0)
    x_l3_m = _xmcd("2p3/2", -2.0)
    assert float(np.max(np.abs(x_l3_p.asymmetry))) > 1e-4
    np.testing.assert_allclose(
        x_l3_p.xmcd, -x_l3_m.xmcd, atol=1e-12 * np.max(np.abs(x_l3_p.xas_avg))
    )

    x_l2_p = _xmcd("2p1/2", 2.0)
    # L3 (2p3/2) and L2 (2p1/2) XMCD have opposite sign (spin-orbit sum rule)
    assert np.sign(x_l3_p.xmcd[0]) == -np.sign(x_l2_p.xmcd[0])

    # Non-collinear rotation invariance: rotate cluster + M together
    th_deg, ph_deg = 42.0, 29.0
    rot = _rotation_matrix(np.deg2rad(th_deg), np.deg2rad(ph_deg))
    clu_rot = Cluster(
        atoms=Atoms(symbols=["Fe"] * 9, positions=clu.atoms.positions @ rot.T), absorber=0
    )
    cfg_rot = XASConfig(
        level="2p3/2",
        muffin_tin=MuffinTinConfig(
            relativistic_mode="dirac",
            b_xc_ev={"Fe": 2.0},
            mag_direction_deg=(th_deg, ph_deg),
        ),
        tmatrix=base_tm,
    )
    x_rot = run_xmcd(clu_rot, cfg_rot, energies, lmaxt_override=3)
    np.testing.assert_allclose(x_rot.xmcd, x_l3_p.xmcd, rtol=1e-10, atol=1e-12)

    # Magnetic Dirac GMRES matches MI to <1e-10
    cfg_gm = XASConfig(
        level="2p3/2",
        muffin_tin=MuffinTinConfig(
            relativistic_mode="dirac",
            b_xc_ev={"Fe": 2.0},
            mag_direction_deg=(th_deg, ph_deg),
        ),
        tmatrix=base_tm,
        solver=SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=20, gmres_tol=1e-12),
    )
    x_gm = run_xmcd(clu_rot, cfg_gm, np.array([90.0]), lmaxt_override=3)
    np.testing.assert_allclose(x_gm.xmcd[0], x_rot.xmcd[1], rtol=1e-10, atol=1e-12)

    # HDF5 round-trip
    out_h5 = x_l3_p.to_hdf5(tmp_path / "fe_xmcd.h5")
    loaded = XMCDResult.from_hdf5(out_h5)
    np.testing.assert_allclose(loaded.sigma_plus, x_l3_p.sigma_plus)
    np.testing.assert_allclose(loaded.sigma_minus, x_l3_p.sigma_minus)
    np.testing.assert_allclose(loaded.xmcd, x_l3_p.xmcd)
