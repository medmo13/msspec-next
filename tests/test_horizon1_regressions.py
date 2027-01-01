"""Regression tests for Horizon 1 (v0.0.23+): XAS positivity, Block-GMRES restart safety,
radial LSDA R_MT boundary hygiene, and XMCD sum-rule step-edge modes.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from ase import Atoms

from msspec.cluster import Cluster
from msspec.config import (
    DetectorConfig,
    ExchangeCorrelation,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
    TMatrixConfig,
    VibrationalConfig,
    validate_supported_options,
)
from msspec.ped import run_ped_dirac, run_ped_multi_emitter, scan_energy, scan_theta
from msspec.phagen import compute_dirac_potential_and_tmatrix, compute_lsda_bxc_profile
from msspec.phagen_bridge import RadialData, TMatrixData
from msspec.xas import (
    XASConfig,
    XASResult,
    XMCDResult,
    run_xas,
    run_xas_point,
    run_xmcd,
    xmcd_sum_rules,
)


def _bcc_fe_9() -> Cluster:
    h = 0.5 * 2.866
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


def _fcc_cu_13() -> Cluster:
    a = 3.615
    h = 0.5 * a
    pos = [[0.0, 0.0, 0.0]]
    for sx in (-h, h):
        for sy in (-h, h):
            pos.append([sx, sy, 0.0])
            pos.append([sx, 0.0, sy])
            pos.append([0.0, sx, sy])
    return Cluster(atoms=Atoms(symbols=["Cu"] * 13, positions=pos), absorber=0)


def _fcc_au_9() -> Cluster:
    a = 4.08
    h = 0.5 * a
    pos = [
        [0.0, 0.0, 0.0],
        [h, h, 0.0],
        [h, -h, 0.0],
        [-h, h, 0.0],
        [-h, -h, 0.0],
        [h, 0.0, -h],
        [-h, 0.0, -h],
        [0.0, h, -h],
        [0.0, -h, -h],
    ]
    return Cluster(atoms=Atoms(symbols=["Au"] * 9, positions=pos), absorber=0)


def test_xas_default_real_hl_is_strictly_positive() -> None:
    """Default XASConfig uses HL_REAL and yields strictly positive sigma/sigma0 on 5..150 eV."""
    cfg_default = XASConfig(level="2p3/2")
    assert cfg_default.tmatrix.exchange_correlation == ExchangeCorrelation.HEDIN_LUNDQVIST_REAL

    energies = np.array([5.0, 15.0, 30.0, 60.0, 100.0, 150.0])
    fe = _bcc_fe_9()
    cu = _fcc_cu_13()

    res_fe_sc = run_xas(
        fe,
        XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(relativistic_mode="non_relativistic"),
            tmatrix=TMatrixConfig(
                exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_REAL,
                lmax_mode="imposed",
                lmaxt=3,
            ),
        ),
        energies,
        lmaxt_override=3,
    )
    assert np.all(res_fe_sc.sigma > 0.0)
    assert np.all(res_fe_sc.sigma0 > 0.0)

    res_fe_dirac = run_xas(
        fe,
        XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
            tmatrix=TMatrixConfig(
                exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_REAL,
                lmax_mode="imposed",
                lmaxt=3,
            ),
        ),
        energies,
        lmaxt_override=3,
    )
    assert np.all(res_fe_dirac.sigma > 0.0)
    assert np.all(res_fe_dirac.sigma0 > 0.0)

    res_cu = run_xas(
        cu,
        XASConfig(
            level="2p",
            tmatrix=TMatrixConfig(
                exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_REAL,
                lmax_mode="imposed",
                lmaxt=3,
            ),
        ),
        energies,
        lmaxt_override=3,
    )
    assert np.all(res_cu.sigma > 0.0)
    assert np.all(res_cu.sigma0 > 0.0)


def test_xas_complex_hl_positive_with_irreg_and_negative_tl_warns() -> None:
    """With the irregular radial Green's function, HL_COMPLEX is strictly positive on 5..150 eV
    for both scalar and Dirac XAS; synthetic negative Im(tl) still triggers UserWarning.
    """
    fe = _bcc_fe_9()
    energies = np.array([5.0, 15.0, 30.0, 60.0, 100.0, 150.0])
    for mode in ("non_relativistic", "dirac"):
        cfg_cplx = XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(relativistic_mode=mode),
            tmatrix=TMatrixConfig(
                exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX,
                lmax_mode="imposed",
                lmaxt=3,
            ),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = run_xas(fe, cfg_cplx, energies, lmaxt_override=3)
        assert not any("Negative" in str(w.message) for w in caught), (
            f"Unexpected negative-XAS warning for mode={mode}: {[str(w.message) for w in caught]}"
        )
        assert np.all(res.sigma > 0.0), f"Non-positive sigma for mode={mode}: {res.sigma}"
        assert np.all(res.sigma0 > 0.0), f"Non-positive sigma0 for mode={mode}: {res.sigma0}"

    # Verify the negative-cross-section UserWarning guard using a synthetic negative Im(tl)
    n_types = len(fe)
    tl_neg = np.zeros((4, n_types), dtype=np.complex128, order="F")
    tl_neg[0, 0] = -0.1j
    tl_neg[2, 0] = -0.2j
    tmat_neg = TMatrixData(
        k_wave=2.0 + 0.0j,
        lmax_type=np.full(n_types, 3, dtype=np.int32),
        tl=tl_neg,
        n_types=n_types,
        lmax_global=3,
    )
    rad_neg = RadialData(
        regular=np.array([1.0 + 0.0j, 1.0 + 0.0j, 0.0j, 0.0j, 0.0j], dtype=np.complex128)
    )
    atypes = np.arange(1, n_types + 1, dtype=np.int32)
    cfg_warn = XASConfig(
        level="2p3/2",
        tmatrix=TMatrixConfig(
            exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX,
            lmax_mode="imposed",
            lmaxt=3,
        ),
    )
    with warnings.catch_warnings(record=True) as caught_neg:
        warnings.simplefilter("always")
        run_xas_point(fe, atypes, tmat_neg, rad_neg, cfg_warn, 15.0)
    assert any("Negative" in str(w.message) for w in caught_neg), (
        "Expected UserWarning for synthetic negative XAS cross section"
    )


def test_block_gmres_short_restart_matches_mi() -> None:
    """Block-GMRES with gmres_restart=2 exercises restarts without stale y_sol contamination."""
    clu = _fcc_au_9()
    thetas = np.array([0.0, 22.5, 45.0, 60.0])
    phis = np.zeros_like(thetas)
    base_mt = MuffinTinConfig(relativistic_mode="dirac")
    base_tm = TMatrixConfig(lmax_mode="imposed", lmaxt=4)
    src = SourceConfig(photon_energy_ev=1486.6, polarization=Polarization.CIRCULAR_LEFT)

    cfg_mi = PEDConfig(
        level="4f7/2",
        kinetic_energy_ev=400.0,
        muffin_tin=base_mt,
        source=src,
        tmatrix=base_tm,
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_gm2 = PEDConfig(
        level="4f7/2",
        kinetic_energy_ev=400.0,
        muffin_tin=base_mt,
        source=src,
        tmatrix=base_tm,
        solver=SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=2, gmres_tol=1e-10),
    )
    c_d, g_d, dm = compute_dirac_potential_and_tmatrix(clu, cfg_mi, lmaxt_override=4)
    r_mi = run_ped_dirac(c_d, g_d, dm, cfg_mi, thetas, phis)
    r_gm = run_ped_dirac(c_d, g_d, dm, cfg_gm2, thetas, phis)

    rel_err = float(
        np.linalg.norm(r_gm.cross_section - r_mi.cross_section) / np.linalg.norm(r_mi.cross_section)
    )
    assert rel_err < 1e-9, f"Block-GMRES(2) vs MI rel_err={rel_err:.3e}"
    assert r_mi.spin_polarization is not None and r_gm.spin_polarization is not None
    np.testing.assert_allclose(r_gm.spin_polarization, r_mi.spin_polarization, atol=1e-9)


def test_radial_lsda_rmt_no_gibbs_overshoot() -> None:
    """Radial LSDA profile stays non-negative and smoothly approaches R_MT with zero overshoot."""
    r_mt = 2.4
    r = np.linspace(r_mt / 440, 1.2 * r_mt, 528)
    rho = 18.0 * (r / 0.18) ** 2 * np.exp(-r / 0.12) + 8.0 * (r / 0.75) ** 3 * np.exp(-r / 0.38)
    b_prof = compute_lsda_bxc_profile(r, rho, r_mt, 2.2)
    inside = r <= r_mt
    outside = r > r_mt
    assert np.all(b_prof[inside] >= 0.0)
    assert np.all(b_prof[outside] == 0.0)

    # End-to-end near-edge radial LSDA XMCD flip antisymmetry on bcc Fe(001)
    fe = _bcc_fe_9()
    en = np.array([5.0, 12.0])
    tm = TMatrixConfig(
        exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_REAL,
        imaginary_part_ev=0.4,
        lmax_mode="imposed",
        lmaxt=3,
    )
    xp = run_xmcd(
        fe,
        XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(
                relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": 2.2}
            ),
            tmatrix=tm,
        ),
        en,
        lmaxt_override=3,
    )
    xm = run_xmcd(
        fe,
        XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(
                relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": -2.2}
            ),
            tmatrix=tm,
        ),
        en,
        lmaxt_override=3,
    )
    assert np.all(xp.sigma_plus > 0.0) and np.all(xp.sigma_minus > 0.0)
    err = float(np.max(np.abs(xp.xmcd + xm.xmcd)) / np.max(np.abs(xp.xas_avg)))
    assert err < 1e-12


def test_xmcd_sum_rules_step_edge_modes() -> None:
    """xmcd_sum_rules supports auto, combined, separate_edges, none and rejects invalid modes."""
    e3 = np.linspace(700.0, 715.0, 301)
    e2 = np.linspace(715.0, 730.0, 301)
    l3_avg = (
        1.0
        + 3.0 * np.exp(-0.5 * ((e3 - 707.0) / 1.0) ** 2)
        + 0.5 * (0.5 + np.arctan((e3 - 707.0) / 0.5) / np.pi)
    )
    l2_avg = (
        1.5
        + 1.5 * np.exp(-0.5 * ((e2 - 720.0) / 1.0) ** 2)
        + 0.3 * (0.5 + np.arctan((e2 - 720.0) / 0.5) / np.pi)
    )
    d3 = -0.8 * np.exp(-0.5 * ((e3 - 707.0) / 1.0) ** 2)
    d2 = 0.7 * np.exp(-0.5 * ((e2 - 720.0) / 1.0) ** 2)
    l3 = XMCDResult(e3, l3_avg + 0.5 * d3, l3_avg - 0.5 * d3, "test")
    l2 = XMCDResult(e2, l2_avg + 0.5 * d2, l2_avg - 0.5 * d2, "test")

    sr_auto_on = xmcd_sum_rules(l3, l2, n_holes=3.39, step_edge_subtract=True)
    sr_comb = xmcd_sum_rules(l3, l2, n_holes=3.39, step_edge_mode="combined")
    sr_sep = xmcd_sum_rules(l3, l2, n_holes=3.39, step_edge_mode="separate_edges")
    sr_none = xmcd_sum_rules(l3, l2, n_holes=3.39, step_edge_mode="none")
    sr_auto_off = xmcd_sum_rules(l3, l2, n_holes=3.39, step_edge_subtract=False)

    assert sr_auto_on == sr_comb
    assert sr_auto_off == sr_none
    assert sr_sep.r > 0.0 and sr_sep.r < sr_none.r
    assert sr_sep.m_spin_eff_mu_b > 0.0
    assert sr_sep.m_orb_mu_b > 0.0
    with pytest.raises(ValueError, match="step_edge_mode"):
        xmcd_sum_rules(l3, l2, n_holes=3.39, step_edge_mode="bogus")


def test_validate_supported_options_rejects_unwired_fields() -> None:
    """Non-default unwired config/cluster options fail fast with NotImplementedError."""
    cu = _fcc_cu_13()
    base_cfg = PEDConfig(level="2p", kinetic_energy_ev=400.0)
    validate_supported_options(cu, base_cfg)

    for attr in ("mt_radius", "mt_radius_scale", "forward_angle", "backward_angle", "ra_cutoff"):
        bad = cu.copy()
        val = np.ones(len(cu), dtype=np.int32 if attr == "ra_cutoff" else np.float64)
        setattr(bad, attr, val)
        with pytest.raises(NotImplementedError, match=attr):
            validate_supported_options(bad, base_cfg)

    bad_cfgs = [
        ("tl_threshold", PEDConfig("2p", 400.0, tmatrix=TMatrixConfig(tl_threshold=1e-4))),
        ("max_tl", PEDConfig("2p", 400.0, tmatrix=TMatrixConfig(max_tl={"Cu": 5}))),
        (
            "average_sampling",
            PEDConfig("2p", 400.0, detector=DetectorConfig(average_sampling="low")),
        ),
        (
            "use_debye_model",
            PEDConfig("2p", 400.0, vibrations=VibrationalConfig(use_debye_model=True)),
        ),
        (
            "vibration_scaling",
            PEDConfig("2p", 400.0, vibrations=VibrationalConfig(vibration_scaling=1.5)),
        ),
        (
            "averaged_tl",
            PEDConfig("2p", 400.0, vibrations=VibrationalConfig(mode="averaged_tl")),
        ),
        (
            "ra_cutoff_damping",
            PEDConfig("2p", 400.0, solver=SolverConfig(ra_cutoff_damping=0.1)),
        ),
    ]
    for label, cfg in bad_cfgs:
        with pytest.raises(NotImplementedError, match=label):
            validate_supported_options(cu, cfg)

    # hydrogen_radius_ang != 0.9 allowed when no H present, rejected when Z=1 present
    h_cfg = PEDConfig("2p", 400.0, muffin_tin=MuffinTinConfig(hydrogen_radius_ang=1.1))
    validate_supported_options(cu, h_cfg)
    cu_h = Cluster(
        atoms=Atoms(symbols=["Cu", "H"], positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]),
        absorber=0,
    )
    with pytest.raises(NotImplementedError, match="hydrogen_radius_ang"):
        validate_supported_options(cu_h, h_cfg)


def test_result_plot_smoke_and_scan_consistency() -> None:
    """Result plot() helpers render cleanly and multi-emitter/energy scans match point calls."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    from msspec.leed import LEEDResult
    from msspec.results import PEDResult

    th = np.array([0.0, 20.0, 40.0])
    ph = np.zeros(3)
    ped_res = PEDResult(th, ph, 400.0, np.ones(3), np.array([1.0, 1.2, 0.9]), "MI")
    xas_res = XASResult(np.array([10.0, 20.0]), np.array([1.0, 1.1]), np.array([0.9, 1.0]), "MI")
    leed_res = LEEDResult(
        th,
        ph,
        100.0,
        np.array([1.0 + 0.0j, 0.8 + 0.2j, 0.5 - 0.1j]),
        np.array([1.0, 0.68, 0.26]),
        "MI",
    )
    xmcd_res = XMCDResult(
        np.array([5.0, 10.0]), np.array([1.0, 1.2]), np.array([0.9, 1.1]), "GMRES"
    )
    for res in (ped_res, xas_res, leed_res, xmcd_res):
        fig = res.plot()
        assert fig is not None and len(fig.axes) >= 1
        plt.close(fig)

    cu = _fcc_cu_13()
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=300.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    r_single = scan_theta(cu, cfg, np.array([0.0, 30.0]), phi_deg=0.0, lmaxt_override=4)
    r_multi = run_ped_multi_emitter(
        [cu, cu], [0.25, 0.75], cfg, np.array([0.0, 30.0]), np.zeros(2), lmaxt_override=4
    )
    np.testing.assert_allclose(r_multi.cross_section, r_single.cross_section, rtol=1e-12)
    np.testing.assert_allclose(r_multi.direct_signal, r_single.direct_signal, rtol=1e-12)

    e_scan = scan_energy(cu, cfg, [200.0, 300.0], theta_deg=0.0, phi_deg=0.0, lmaxt_override=4)
    np.testing.assert_allclose(e_scan.cross_section[1], r_single.cross_section[0], rtol=1e-12)
