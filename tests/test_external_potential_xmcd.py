"""Tests for v0.0.32 external spin-resolved potentials and SCF 3d white-line XMCD."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from msspec.cluster import Cluster
from msspec.config import MuffinTinConfig, PEDConfig, TMatrixConfig
from msspec.phagen import RY_TO_EV
from msspec.potential import (
    SitePotential,
    SpinResolvedPotential,
    build_scf_3d_potential,
    compute_dirac_tmatrix_from_potential,
)
from msspec.xas import XASConfig, run_xas_dirac_point, run_xmcd, xmcd_sum_rules


def _bcc_fe_9(a_bcc: float = 2.866) -> Cluster:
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


def _sample_potential(b_ev: float = 1.0) -> SpinResolvedPotential:
    r_mt = 2.35
    r = np.linspace(r_mt / 200, r_mt, 200)
    v_raw = -2.0 * 26.0 / r * np.exp(-r / 0.672)
    v_avg = v_raw - v_raw[-1]
    b_xc = np.full_like(r, b_ev / RY_TO_EV)
    site = SitePotential.from_v_up_v_dn("Fe", 26, r, v_avg - b_xc, v_avg + b_xc, r_mt)
    return SpinResolvedPotential(sites={"Fe": site}, v_con_ry=0.0, e_fermi_ry=0.2)


def test_site_potential_and_hdf5_roundtrip(tmp_path: Path) -> None:
    """SitePotential conversions, validation, and SpinResolvedPotential HDF5 round-trip."""
    pot = _sample_potential(1.2)
    s = pot.sites["Fe"]
    np.testing.assert_allclose(s.v_up_ry, s.v_avg_ry - s.b_xc_ry, rtol=1e-14)
    np.testing.assert_allclose(s.v_dn_ry, s.v_avg_ry + s.b_xc_ry, rtol=1e-14)
    np.testing.assert_allclose(s.b_xc_ry * RY_TO_EV, 1.2, rtol=1e-10)

    h5_path = pot.to_hdf5(tmp_path / "fe_pot.h5")
    loaded = SpinResolvedPotential.from_hdf5(h5_path)
    assert loaded.v_con_ry == pot.v_con_ry
    assert loaded.e_fermi_ry == pot.e_fermi_ry
    np.testing.assert_allclose(loaded.sites["Fe"].v_avg_ry, s.v_avg_ry)
    np.testing.assert_allclose(loaded.sites["Fe"].b_xc_ry, s.b_xc_ry)

    with pytest.raises(ValueError, match="strictly increasing"):
        SitePotential.from_v_avg_b_xc(
            "Fe", 26, np.linspace(2.0, 0.1, 20), np.zeros(20), np.zeros(20), 2.0
        )


def test_external_potential_dirac_invariants_and_rotation() -> None:
    """External potential Dirac solver satisfies B=0 diagonality, PD irreg_mag & rotation."""
    fe = _bcc_fe_9()
    pot_b0 = _sample_potential(0.0)
    cfg = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=10.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        tmatrix=TMatrixConfig(imaginary_part_ev=0.0, lmax_mode="imposed", lmaxt=3),
    )
    _, _, dm0 = compute_dirac_tmatrix_from_potential(fe, pot_b0, cfg, 10.0 / RY_TO_EV)
    assert dm0.t_mat_mag is not None and dm0.irreg_mag is not None
    # Strictly diagonal at B_xc = 0 and satisfies generalized optical theorem
    t0 = dm0.t_mat_mag[:, :, 0]
    off_diag = t0 - np.diag(np.diag(t0))
    assert float(np.max(np.abs(off_diag))) < 1e-12
    anti_h = (t0 - t0.conj().T) / (2.0j)
    # Note: phagen conjugates T so Im(+T) = T^dagger T
    opt_err = float(np.max(np.abs(anti_h - t0.conj().T @ t0)))
    assert opt_err < 1e-10

    # Non-zero B_xc: Im_H(irreg_mag[8:18, 8:18]) is symmetric and positive-definite
    pot_b = _sample_potential(1.5)
    cfg_cx = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=10.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        tmatrix=TMatrixConfig(imaginary_part_ev=0.4, lmax_mode="imposed", lmaxt=3),
    )
    cz, gz, dz = compute_dirac_tmatrix_from_potential(fe, pot_b, cfg_cx, 10.0 / RY_TO_EV)
    assert dz.irreg_mag is not None
    block = dz.irreg_mag[8:18, 8:18]
    np.testing.assert_allclose(block, block.T, atol=1e-12, rtol=1e-12)
    im_h = (block - block.conj().T) / (2.0j)
    assert float(np.min(np.linalg.eigvalsh(im_h))) > 0.0

    # Non-collinear rotation invariance on isotropic XAS
    th_deg, ph_deg = 38.0, 27.0
    ct, st = np.cos(np.deg2rad(th_deg)), np.sin(np.deg2rad(th_deg))
    cp, sp = np.cos(np.deg2rad(ph_deg)), np.sin(np.deg2rad(ph_deg))
    rot = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]]) @ np.array(
        [[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]]
    )
    fe_rot = Cluster(
        atoms=Atoms(symbols=["Fe"] * 9, positions=fe.atoms.positions @ rot.T), absorber=0
    )
    cfg_rot = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=10.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac", mag_direction_deg=(th_deg, ph_deg)),
        tmatrix=TMatrixConfig(imaginary_part_ev=0.4, lmax_mode="imposed", lmaxt=3),
    )
    cr, gr, dr = compute_dirac_tmatrix_from_potential(fe_rot, pot_b, cfg_rot, 10.0 / RY_TO_EV)
    sz = run_xas_dirac_point(cz, gz, dz, XASConfig(level="2p3/2", polarization="isotropic"), 10.0)
    sr = run_xas_dirac_point(cr, gr, dr, XASConfig(level="2p3/2", polarization="isotropic"), 10.0)
    np.testing.assert_allclose(sr, sz, rtol=1e-10, atol=1e-12)


def test_scf_3d_potential_and_fermi_xmcd_sum_rules() -> None:
    """SCF 3d potential converges and yields positive white-line Fe XMCD & sum rule."""
    pot, scf = build_scf_3d_potential("Fe", 26, target_moment_mu_b=2.2, target_d_holes=3.39)
    assert scf.converged
    assert scf.m_spin_scf_mu_b == pytest.approx(2.2, abs=0.02)
    assert scf.exchange_splitting_ev > 0.5
    assert pot.e_fermi_ry > 0.0

    fe = _bcc_fe_9()
    energies = np.linspace(0.5, 16.0, 16)
    mt = MuffinTinConfig(relativistic_mode="dirac")
    tm3 = TMatrixConfig(imaginary_part_ev=0.4, lmax_mode="imposed", lmaxt=3)
    tm2 = TMatrixConfig(imaginary_part_ev=0.6, lmax_mode="imposed", lmaxt=3)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        l3 = run_xmcd(
            fe,
            XASConfig(level="2p3/2", muffin_tin=mt, tmatrix=tm3),
            energies,
            lmaxt_override=3,
            potential=pot,
            energy_reference="fermi",
        )
        l2 = run_xmcd(
            fe,
            XASConfig(level="2p1/2", muffin_tin=mt, tmatrix=tm2),
            energies,
            lmaxt_override=3,
            potential=pot,
            energy_reference="fermi",
        )
    assert not [w for w in caught if "negative" in str(w.message).lower()]
    assert float(np.min(l3.sigma_plus)) > 0.0 and float(np.min(l2.sigma_plus)) > 0.0
    sr = xmcd_sum_rules(l3, l2, n_holes=3.39, step_edge_mode="none")
    assert sr.r > 0.0
    assert np.isfinite(sr.m_spin_eff_mu_b) and np.isfinite(sr.m_orb_mu_b)
    # With physically constant e_photon = E_edge + E_k (v0.0.33 fix removing the 18x tail ramp),
    # the toy Yukawa+square-envelope SCF yields positive m_spin_eff and small |m_orb/m_spin|
    # (ab-initio radial 3d SO self-consistency arrives via DFT importers in v0.0.35).
    assert 0.15 < sr.m_spin_eff_mu_b < 2.5
    assert abs(sr.m_orb_over_m_spin) < 0.15
