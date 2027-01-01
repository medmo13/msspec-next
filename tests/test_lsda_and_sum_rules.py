"""Tests for radial LSDA B_xc(r) and Thole-Carra-Chen L2,3 XMCD sum rules."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from msspec.cluster import Cluster
from msspec.config import MuffinTinConfig, TMatrixConfig
from msspec.phagen import RY_TO_EV, compute_lsda_bxc_profile
from msspec.xas import XASConfig, XMCDResult, run_xmcd, xmcd_sum_rules


def _synthetic_fe_density(r_mt: float = 2.4, n_pts: int = 440) -> tuple[np.ndarray, np.ndarray]:
    """Smooth spherical 4*pi*r^2*n(r) resembling a 3d transition-metal muffin-tin density."""
    r = np.linspace(r_mt / n_pts, r_mt, n_pts)
    # Compact core + broader 3d/4s valence shell integrating to ~24 electrons inside R_MT
    rho_core = 18.0 * (r / 0.18) ** 2 * np.exp(-r / 0.12)
    rho_val = 8.0 * (r / 0.75) ** 3 * np.exp(-r / 0.38)
    raw = rho_core + rho_val
    norm = float(np.trapezoid(raw, r))
    rho_4pir2 = raw * (24.0 / norm)
    return r, rho_4pir2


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


def test_lsda_bxc_zero_and_odd_symmetry() -> None:
    """Radial LSDA B_xc(r) vanishes at m=0 and is strictly odd in site moment m."""
    r, rho = _synthetic_fe_density()
    r_mt = float(r[-1])

    b_zero = compute_lsda_bxc_profile(r, rho, r_mt, 0.0)
    np.testing.assert_array_equal(b_zero, 0.0)

    b_pos = compute_lsda_bxc_profile(r, rho, r_mt, 2.2)
    b_neg = compute_lsda_bxc_profile(r, rho, r_mt, -2.2)
    np.testing.assert_allclose(b_pos, -b_neg, atol=1e-15, rtol=1e-14)
    assert np.all(np.isfinite(b_pos))
    assert float(np.min(b_pos)) >= 0.0
    # Valence-region peak exchange field should be in a physically realistic Fe range (0.5-3.5 eV)
    peak_ev = float(np.max(b_pos)) * RY_TO_EV
    assert 0.5 < peak_ev < 3.5, f"Unexpected Fe radial LSDA peak B_xc = {peak_ev:.3f} eV"

    # Field vanishes strictly outside R_MT
    r_ext = np.linspace(r_mt / 440, 1.3 * r_mt, 500)
    rho_ext = np.interp(r_ext, r, rho, right=rho[-1] * 0.5)
    b_ext = compute_lsda_bxc_profile(r_ext, rho_ext, r_mt, 2.2)
    assert np.all(b_ext[r_ext > r_mt] == 0.0)


def test_lsda_bxc_validation_and_mutually_exclusive_config() -> None:
    """Invalid radial LSDA inputs and conflicting MuffinTinConfig fields raise ValueError."""
    r, rho = _synthetic_fe_density(n_pts=100)
    with pytest.raises(ValueError):
        compute_lsda_bxc_profile(r, rho, -1.0, 2.2)
    with pytest.raises(ValueError):
        compute_lsda_bxc_profile(r, rho[:-1], 2.4, 2.2)
    with pytest.raises(ValueError, match="not both"):
        MuffinTinConfig(
            relativistic_mode="dirac",
            b_xc_ev={"Fe": 1.5},
            magnetic_moments_mu_b={"Fe": 2.2},
        )


def test_xmcd_sum_rules_analytic_lorentzian_and_chen1995() -> None:
    """Sum rules recover exact analytical (p, q, r) and Chen et al. (1995) Fe ratio 0.043."""
    n_holes = 3.39
    e_l3 = np.linspace(685.0, 718.0, 4001)
    e_l2 = np.linspace(715.0, 750.0, 4001)
    w = 0.6

    # Analytic normalized Lorentzians integrated on [a, b]
    def _lor(e: np.ndarray, e0: float) -> np.ndarray:
        return (w / np.pi) / ((e - e0) ** 2 + w**2)

    def _lor_int(e: np.ndarray, e0: float) -> float:
        return float((np.arctan((e[-1] - e0) / w) - np.arctan((e[0] - e0) / w)) / np.pi)

    p_target = -1.0
    q_target = -0.1714  # gives m_orb / m_spin_eff = 2q / (9p - 6q) = 0.04300
    a_l3_d = p_target / _lor_int(e_l3, 706.8)
    a_l2_d = (q_target - p_target) / _lor_int(e_l2, 719.9)

    r_target = 9.099
    a_l3_s = (2.0 / 3.0) * r_target / _lor_int(e_l3, 706.8)
    a_l2_s = (1.0 / 3.0) * r_target / _lor_int(e_l2, 719.9)

    s3_avg = 0.5 * a_l3_s * _lor(e_l3, 706.8)
    d3 = a_l3_d * _lor(e_l3, 706.8)
    s2_avg = 0.5 * a_l2_s * _lor(e_l2, 719.9)
    d2 = a_l2_d * _lor(e_l2, 719.9)

    l3 = XMCDResult(e_l3, s3_avg + 0.5 * d3, s3_avg - 0.5 * d3, "synthetic")
    l2 = XMCDResult(e_l2, s2_avg + 0.5 * d2, s2_avg - 0.5 * d2, "synthetic")

    res = xmcd_sum_rules(l3, l2, n_holes=n_holes, polarization_degree=1.0, step_edge_subtract=False)
    assert res.p == pytest.approx(p_target, rel=1e-4)
    assert res.q == pytest.approx(q_target, rel=1e-4)
    assert res.r == pytest.approx(r_target, rel=1e-4)
    assert res.m_spin_eff_mu_b == pytest.approx(1.98, rel=5e-3)
    assert res.m_orb_mu_b == pytest.approx(0.085, rel=5e-3)
    assert res.m_orb_over_m_spin == pytest.approx(0.043, rel=5e-3)

    # Magnetization reversal flips both moments while preserving their ratio
    l3_rev = XMCDResult(e_l3, l3.sigma_minus, l3.sigma_plus, "synthetic")
    l2_rev = XMCDResult(e_l2, l2.sigma_minus, l2.sigma_plus, "synthetic")
    res_rev = xmcd_sum_rules(l3_rev, l2_rev, n_holes=n_holes, step_edge_subtract=False)
    assert res_rev.m_orb_mu_b == pytest.approx(-res.m_orb_mu_b, rel=1e-12)
    assert res_rev.m_spin_eff_mu_b == pytest.approx(-res.m_spin_eff_mu_b, rel=1e-12)
    assert res_rev.m_orb_over_m_spin == pytest.approx(res.m_orb_over_m_spin, rel=1e-12)


def test_bcc_fe_radial_lsda_xmcd_and_sum_rules() -> None:
    """End-to-end bcc Fe magnetic Dirac XMCD with radial LSDA B_xc(r) and sum rules."""
    clu_fe = _make_bcc_fe_cluster()
    energies = np.linspace(40.0, 140.0, 11)
    tm = TMatrixConfig(lmax_mode="imposed", lmaxt=3)

    l3_p = run_xmcd(
        clu_fe,
        XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(
                relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": 2.2}
            ),
            tmatrix=tm,
        ),
        energies,
        lmaxt_override=3,
    )
    l3_m = run_xmcd(
        clu_fe,
        XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(
                relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": -2.2}
            ),
            tmatrix=tm,
        ),
        energies,
        lmaxt_override=3,
    )
    l2_p = run_xmcd(
        clu_fe,
        XASConfig(
            level="2p1/2",
            muffin_tin=MuffinTinConfig(
                relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": 2.2}
            ),
            tmatrix=tm,
        ),
        energies,
        lmaxt_override=3,
    )

    flip_err = float(np.max(np.abs(l3_p.xmcd + l3_m.xmcd)) / np.max(np.abs(l3_p.xas_avg)))
    assert flip_err < 1e-12
    # Opposite XMCD sign between L3 and L2 edges
    assert np.all(np.sign(l3_p.xmcd) == -np.sign(l2_p.xmcd))
    assert float(np.max(np.abs(l3_p.xmcd))) > 1e-5

    sr = xmcd_sum_rules(l3_p, l2_p, n_holes=3.39, step_edge_subtract=False)
    assert np.isfinite(sr.m_orb_mu_b) and np.isfinite(sr.m_spin_eff_mu_b)
    assert abs(sr.m_spin_eff_mu_b) > 0.0


def test_large_cluster_bcc_fe_n51_lmax4_xmcd_convergence() -> None:
    """N=51, lmax=4 bcc Fe radial LSDA HL_COMPLEX XMCD runs cleanly via Block-GMRES."""
    import warnings

    from msspec.config import ExchangeCorrelation, MSAlgorithm, SolverConfig

    shell_map: dict[float, list[list[float]]] = {}
    a_bcc = 2.866
    for ix in range(-4, 5):
        for iy in range(-4, 5):
            for iz in range(-4, 5):
                for fx, fy, fz in ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)):
                    p = np.array([ix + fx, iy + fy, iz + fz], dtype=np.float64) * a_bcc
                    rk = round(float(np.linalg.norm(p)), 6)
                    shell_map.setdefault(rk, []).append(p.tolist())
    pts: list[list[float]] = []
    for rk in sorted(shell_map)[:5]:
        pts.extend(sorted(shell_map[rk]))
    assert len(pts) == 51
    clu_51 = Cluster(atoms=Atoms(symbols=["Fe"] * 51, positions=pts), absorber=0)

    energies = np.array([5.0, 15.0, 25.0])
    mt = MuffinTinConfig(relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": 2.2})
    sol = SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=30, gmres_tol=1e-8)
    tm_l3 = TMatrixConfig(
        exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX,
        imaginary_part_ev=0.4,
        lmax_mode="imposed",
        lmaxt=4,
    )
    tm_l2 = TMatrixConfig(
        exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX,
        imaginary_part_ev=0.8,
        lmax_mode="imposed",
        lmaxt=4,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        l3 = run_xmcd(
            clu_51,
            XASConfig(level="2p3/2", muffin_tin=mt, tmatrix=tm_l3, solver=sol),
            energies,
            lmaxt_override=4,
        )
        l2 = run_xmcd(
            clu_51,
            XASConfig(level="2p1/2", muffin_tin=mt, tmatrix=tm_l2, solver=sol),
            energies,
            lmaxt_override=4,
        )
    neg_warns = [w for w in caught if "negative" in str(w.message).lower()]
    assert not neg_warns, f"Unexpected negative-XAS warning: {neg_warns}"
    assert float(np.min(l3.sigma_plus)) > 0.0 and float(np.min(l3.sigma_minus)) > 0.0
    assert float(np.min(l2.sigma_plus)) > 0.0 and float(np.min(l2.sigma_minus)) > 0.0
    # At 5.0 eV (idx=0) and 25.0 eV (idx=2) away from the lifetime-shifted zero crossing near 15 eV,
    # L3 (2p3/2) and L2 (2p1/2) carry opposite XMCD signs.
    assert np.sign(l3.xmcd[0]) == -np.sign(l2.xmcd[0])
    assert np.sign(l3.xmcd[2]) == -np.sign(l2.xmcd[2])
    sr = xmcd_sum_rules(l3, l2, n_holes=3.39, step_edge_mode="none")
    assert np.isfinite(sr.m_orb_mu_b) and np.isfinite(sr.m_spin_eff_mu_b)
