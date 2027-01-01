"""Tests for v0.0.35: DFT/KKR importers, Z+1 core-hole, HL overlay, (P_c, Q_c) rad_rel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from msspec import (
    ExchangeCorrelation,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    PotentialCache,
    SolverConfig,
    TMatrixConfig,
    XASConfig,
    apply_radial_hl_overlay,
    apply_z_plus_1_core_hole,
    compute_dirac_tmatrix_from_potential,
    hemispherical_cluster,
    import_qe_ppx,
    import_sprkkr_pot,
    import_vasp_locpot_chgcar,
    run_xas_dirac_point,
)
from msspec.phagen_bridge import DiracTMatrixData

FIXTURES = Path(__file__).parent / "fixtures"

SHA_SPRKKR = "95ec2e664517c9d49b86082395be78775edb5d97097310b96397d758b61070f5"
SHA_QE_V = "c7bfaf6f6df141b7f619f1d323fd50ab67aca244674834e97585e5fdc2d9fac6"
SHA_QE_RHO = "037f317dd4dce0b63cc27a985668d28895d3c9c87676038723de8358714e7ff3"
SHA_VASP_LOC = "36bfd17005af872401b177620d21fe3351a12bd78487b2c029cc98ae6659dc77"


def _small_fe_cluster():
    return hemispherical_cluster(bulk("Fe", "bcc", a=2.87), radius=3.0)


def test_importers_sha256_pinned_and_roundtrip() -> None:
    """SPR-KKR .pot, QE pp.x .cube, and VASP LOCPOT+CHGCAR load cleanly w/ SHA-256."""
    pot_spr = import_sprkkr_pot(FIXTURES / "fe_bcc_sprkkr.pot", expected_sha256=SHA_SPRKKR)
    assert "Fe" in pot_spr.sites
    fe_spr = pot_spr.sites["Fe"]
    assert fe_spr.z_nuc == 26
    assert np.all(np.isfinite(fe_spr.v_avg_ry))
    assert np.max(fe_spr.b_xc_ry) > 0.05
    assert abs(pot_spr.e_fermi_ry - 0.55) < 1e-12

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        import_sprkkr_pot(FIXTURES / "fe_bcc_sprkkr.pot", expected_sha256="0" * 64)

    pot_qe = import_qe_ppx(
        FIXTURES / "fe_bcc_qe_v.cube",
        FIXTURES / "fe_bcc_qe_rho.cube",
        r_mt_bohr=2.35,
        nr=64,
        mag_moment_mu_b={"Fe": 2.2},
        expected_sha256=SHA_QE_V,
    )
    assert "Fe" in pot_qe.sites
    assert pot_qe.sites["Fe"].r_mesh_bohr.size == 64
    assert np.max(np.abs(pot_qe.sites["Fe"].b_xc_ry)) > 0.0

    pot_vasp = import_vasp_locpot_chgcar(
        FIXTURES / "fe_bcc_LOCPOT",
        FIXTURES / "fe_bcc_CHGCAR",
        r_mt_bohr=2.35,
        nr=64,
        e_fermi_ev=7.5,
        mag_moment_mu_b={"Fe": 2.2},
        expected_sha256=SHA_VASP_LOC,
    )
    assert "Fe" in pot_vasp.sites
    assert np.all(pot_vasp.sites["Fe"].v_avg_ry < 0.0)
    assert np.max(np.abs(pot_vasp.sites["Fe"].b_xc_ry)) > 0.0


def test_z_plus_1_core_hole_and_radial_hl_overlay() -> None:
    """Z+1 core-hole lowers potential inside R_MT (continuous at edge); HL gives Im < 0."""
    pot = import_sprkkr_pot(FIXTURES / "fe_bcc_sprkkr.pot", expected_sha256=SHA_SPRKKR)
    pot_ch = apply_z_plus_1_core_hole(pot, "Fe", screening_length_bohr=1.2)
    dv = pot_ch.sites["Fe"].v_avg_ry - pot.sites["Fe"].v_avg_ry
    assert dv[0] < -1.0  # strong attractive screening near nucleus
    assert abs(dv[-1]) < 1e-12  # continuous match at R_MT
    assert np.all(dv <= 1e-12)

    pot_hl, gamma_im = apply_radial_hl_overlay(pot, kinetic_energy_ev=30.0)
    assert gamma_im < 0.0
    assert pot_hl.v_con_ry < pot.v_con_ry
    assert np.all(np.isfinite(pot_hl.sites["Fe"].v_avg_ry))


def test_full_dirac_rad_rel_and_nr_limit_and_positive_xas() -> None:
    """Full (P_c, Q_c) rad_rel matches NR limit (c^-2->0) and keeps sigma_XAS > 0."""
    clu = _small_fe_cluster()
    cfg = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=25.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        tmatrix=TMatrixConfig(
            lmaxt=3,
            lmax_mode="imposed",
            exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX,
        ),
    )
    xas_cfg = XASConfig(
        level="2p3/2",
        muffin_tin=cfg.muffin_tin,
        tmatrix=cfg.tmatrix,
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )

    with PotentialCache(clu, cfg, lmaxt_override=3) as cache:
        # Non-relativistic limit: kappa = -(l+1) and kappa = +l must match identically
        rad_nr = cache.eval_dirac_rad_rel(25.0, lmaxt_override=3, nr_limit=True)
        assert rad_nr.shape == (4,)
        assert np.all(np.isfinite(rad_nr))
        assert abs(rad_nr[0]) > 0.0 and abs(rad_nr[2]) > 0.0
        # RK4 discretization difference between kappa=-3 and kappa=+2 is ~1.9e-8 (<< SO splitting)
        np.testing.assert_allclose(rad_nr[2], rad_nr[3], rtol=1e-7, atol=1e-12)

        # Full relativistic (P_c, Q_c): finite spin-orbit splitting between j_f = l±1/2
        rad_rel = cache.eval_dirac_rad_rel(25.0, lmaxt_override=3, nr_limit=False)
        assert np.all(np.isfinite(rad_rel))
        assert abs(rad_rel[2] - rad_rel[3]) > 1e-6 * abs(rad_rel[2])

        # Strictly positive XAS across 0.5..150 eV using exact rad_rel
        for e_ev in (0.5, 5.0, 25.0, 80.0, 150.0):
            clu_o, grp, dmat = cache.eval_dirac(e_ev, lmaxt_override=3, magnetic=False)
            rr = cache.eval_dirac_rad_rel(e_ev, lmaxt_override=3, nr_limit=False)
            dmat_rel = DiracTMatrixData(
                k_wave=dmat.k_wave,
                lmax_type=dmat.lmax_type,
                tl_kappa=dmat.tl_kappa,
                n_types=dmat.n_types,
                lmax_global=dmat.lmax_global,
                rad_minus=dmat.rad_minus,
                rad_plus=dmat.rad_plus,
                irreg_minus=dmat.irreg_minus,
                irreg_plus=dmat.irreg_plus,
                rad_rel=rr,
            )
            sig, sig0 = run_xas_dirac_point(clu_o, grp, dmat_rel, xas_cfg, e_ev)
            assert np.isfinite(sig) and np.isfinite(sig0)
            assert sig > 0.0, f"Expected sigma > 0 at E={e_ev} eV, got {sig}"


def test_imported_sprkkr_potential_drives_magnetic_dirac_xas() -> None:
    """Imported SPR-KKR potential runs directly through Dirac magnetic XAS."""
    pot = import_sprkkr_pot(FIXTURES / "fe_bcc_sprkkr.pot", expected_sha256=SHA_SPRKKR)
    clu = _small_fe_cluster()
    ped_cfg = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=10.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac", b_xc_ev={"Fe": 1.0}),
        tmatrix=TMatrixConfig(lmaxt=2, lmax_mode="imposed"),
    )
    clu_o, grp, dmat = compute_dirac_tmatrix_from_potential(
        clu, pot, ped_cfg, e_ry=pot.e_fermi_ry + 10.0 / 13.605693009, lmaxt_override=2
    )
    xas_cfg = XASConfig(
        level="2p3/2",
        muffin_tin=ped_cfg.muffin_tin,
        tmatrix=ped_cfg.tmatrix,
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    sig, sig0 = run_xas_dirac_point(clu_o, grp, dmat, xas_cfg, 10.0)
    assert np.isfinite(sig) and np.isfinite(sig0)
    assert sig > 0.0
