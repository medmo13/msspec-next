"""Physics-invariant unit tests for XAS, LEED, and AED modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ase import Atoms
from scipy.special import eval_legendre

from msspec import (
    AEDConfig,
    Cluster,
    LEEDConfig,
    LEEDResult,
    XASConfig,
    XASResult,
    run_aed,
    run_leed,
    run_xas,
    run_xas_point,
    scan_aed_theta,
    scan_leed_iv,
)
from msspec.config import MSAlgorithm, SolverConfig, TMatrixConfig
from msspec.phagen_bridge import RadialData, TMatrixData


def _synthetic_tmat(lmax: int = 4) -> tuple[TMatrixData, RadialData]:
    # Physical sign convention: Im(tl) > 0, unitary-like |tl| < 1
    deltas = np.array([0.85, 0.55, 0.30, 0.12, 0.04, 0.01][: lmax + 1], dtype=np.float64)
    if deltas.size < lmax + 1:
        deltas = np.pad(deltas, (0, lmax + 1 - deltas.size), constant_values=0.005)
    tl_col = np.exp(1.0j * deltas) * np.sin(deltas)
    tmat = TMatrixData(
        k_wave=4.0 + 0.08j,
        lmax_type=np.array([lmax], dtype=np.int32),
        tl=np.asfortranarray(tl_col[:, None], dtype=np.complex128),
        n_types=1,
        lmax_global=lmax,
    )
    rad = RadialData(regular=np.array([0.05 + 0.01j, 0.08 - 0.005j, 0j, 0j, 0j]))
    return tmat, rad


def _c4_cluster() -> tuple[Cluster, np.ndarray]:
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.1, 0.0, 0.4],
            [-2.1, 0.0, 0.4],
            [0.0, 2.1, 0.4],
            [0.0, -2.1, 0.4],
        ]
    )
    clu = Cluster(
        atoms=Atoms(symbols=["Mg", "O", "O", "O", "O"], positions=pos),
        absorber=0,
        mean_square_vibration=np.zeros(5),
    )
    return clu, np.ones(5, dtype=np.int32)


def test_xas_invariants_and_hdf5(tmp_path: Path) -> None:
    tmat, rad = _synthetic_tmat(4)
    # 1) Single-atom limit: sigma == sigma0 > 0
    c1 = Cluster(atoms=Atoms(symbols=["Mg"], positions=[[0.0, 0.0, 0.0]]), absorber=0)
    a1 = np.ones(1, dtype=np.int32)
    s, s0 = run_xas_point(c1, a1, tmat, rad, XASConfig(level="2p"), 200.0)
    assert s > 0.0 and s0 > 0.0
    np.testing.assert_allclose(s, s0, rtol=1e-13)

    # 2) Isotropic average == (x + y + z) / 3 and all 5 solvers agree
    clu, at = _c4_cluster()
    sx, _ = run_xas_point(clu, at, tmat, rad, XASConfig(level="2p", polarization="x"), 200.0)
    sy, _ = run_xas_point(clu, at, tmat, rad, XASConfig(level="2p", polarization="y"), 200.0)
    sz, _ = run_xas_point(clu, at, tmat, rad, XASConfig(level="2p", polarization="z"), 200.0)
    si, _ = run_xas_point(
        clu, at, tmat, rad, XASConfig(level="2p", polarization="isotropic"), 200.0
    )
    np.testing.assert_allclose(si, (sx + sy + sz) / 3.0, rtol=1e-13)
    np.testing.assert_allclose(sx, sy, rtol=1e-12)  # C4 symmetry

    # Weakly scattering T-matrix guarantees rapid SE/SM convergence
    tmat_w = TMatrixData(
        k_wave=4.0 + 0.1j,
        lmax_type=np.array([4], dtype=np.int32),
        tl=np.asfortranarray(0.2 * tmat.tl, dtype=np.complex128),
        n_types=1,
        lmax_global=4,
    )
    vals = []
    for sc in (
        SolverConfig(algorithm=MSAlgorithm.MI),
        SolverConfig(algorithm=MSAlgorithm.SM, scattering_order=25),
        SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=25),
        SolverConfig(algorithm=MSAlgorithm.CE, ce_group_size=5),
    ):
        v, _ = run_xas_point(clu, at, tmat_w, rad, XASConfig(level="2p", solver=sc), 200.0)
        vals.append(v)
    for v in vals[1:]:
        np.testing.assert_allclose(v, vals[0], rtol=1e-11)

    # 3) End-to-end pure F2008+ run_xas + HDF5 round-trip
    cfg_e2e = XASConfig(level="2p", tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4))
    res = run_xas(clu, cfg_e2e, [200.0, 240.0], lmaxt_override=4)
    assert np.all(res.sigma > 0.0) and np.all(np.isfinite(res.chi_xafs))
    h5 = res.to_hdf5(tmp_path / "xas.h5")
    loaded = XASResult.from_hdf5(h5)
    np.testing.assert_allclose(loaded.sigma, res.sigma)


def test_leed_partial_wave_reciprocity_c4_and_iv(tmp_path: Path) -> None:
    tmat, _ = _synthetic_tmat(4)
    # 1) Single-atom analytic partial-wave sum: f = (1 / 4pi) * sum (2l+1) t_l P_l(cos theta)
    c1 = Cluster(atoms=Atoms(symbols=["Mg"], positions=[[0.0, 0.0, 0.0]]), absorber=0)
    th_out = np.array([0.0, 30.0, 60.0, 120.0, 180.0])
    ph_out = np.zeros_like(th_out)
    r1 = run_leed(
        c1,
        np.ones(1, dtype=np.int32),
        tmat,
        LEEDConfig(theta_in_deg=0.0, phi_in_deg=0.0, surface_attenuation=False),
        200.0,
        th_out,
        ph_out,
    )
    cs = np.cos(np.deg2rad(th_out))
    expected = sum((2 * ell + 1) * tmat.tl[ell, 0] * eval_legendre(ell, cs) for ell in range(5)) / (
        4.0 * np.pi
    )
    np.testing.assert_allclose(r1.amplitude, expected, rtol=1e-12, atol=1e-13)

    # 2) Time-reversal reciprocity: f(k_out, k_in) == f(-k_in, -k_out)
    clu, at = _c4_cluster()
    th_in, ph_in = 25.0, 18.0
    th_o, ph_o = 135.0, 72.0
    ra = run_leed(
        clu,
        at,
        tmat,
        LEEDConfig(theta_in_deg=th_in, phi_in_deg=ph_in),
        200.0,
        [th_o],
        [ph_o],
    )
    # -k_out has (180 - th_o, ph_o + 180); -k_in has (180 - th_in, ph_in + 180)
    rb = run_leed(
        clu,
        at,
        tmat,
        LEEDConfig(theta_in_deg=180.0 - th_o, phi_in_deg=ph_o + 180.0),
        200.0,
        [180.0 - th_in],
        [ph_in + 180.0],
    )
    np.testing.assert_allclose(ra.amplitude, rb.amplitude, rtol=1e-12, atol=1e-13)

    # 3) C4 azimuthal symmetry at normal incidence + HDF5 round-trip
    rc4 = run_leed(
        clu,
        at,
        tmat,
        LEEDConfig(theta_in_deg=0.0, phi_in_deg=0.0),
        200.0,
        np.full(4, 140.0),
        np.array([0.0, 90.0, 180.0, 270.0]),
    )
    np.testing.assert_allclose(rc4.intensity, rc4.intensity[0], rtol=1e-12)
    loaded = LEEDResult.from_hdf5(rc4.to_hdf5(tmp_path / "leed.h5"))
    np.testing.assert_allclose(loaded.intensity, rc4.intensity)

    # 4) End-to-end LEED I(V)
    en, intens = scan_leed_iv(
        clu,
        LEEDConfig(tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4)),
        [150.0, 200.0],
        theta_out_deg=180.0,
        lmaxt_override=4,
    )
    assert en.shape == (2,) and np.all(intens > 0.0)


def test_aed_isotropy_c4_and_solver_parity() -> None:
    tmat, _ = _synthetic_tmat(4)
    # 1) Single-atom s-wave emitter is strictly isotropic
    c1 = Cluster(atoms=Atoms(symbols=["Mg"], positions=[[0.0, 0.0, 0.0]]), absorber=0)
    th = np.array([0.0, 25.0, 50.0, 70.0])
    ph = np.array([0.0, 33.0, 120.0, 250.0])
    r1 = run_aed(
        c1,
        np.ones(1, dtype=np.int32),
        tmat,
        AEDConfig(kinetic_energy_ev=200.0, l_emit=0),
        th,
        ph,
        iatts=0,
    )
    np.testing.assert_allclose(r1.cross_section, r1.cross_section[0], rtol=1e-14)

    # 2) C4 symmetry + MI == SM == SE == CE (weak scattering)
    clu, at = _c4_cluster()
    tmat_w = TMatrixData(
        k_wave=4.0 + 0.1j,
        lmax_type=np.array([4], dtype=np.int32),
        tl=np.asfortranarray(0.2 * tmat.tl, dtype=np.complex128),
        n_types=1,
        lmax_global=4,
    )
    rc4 = run_aed(
        clu,
        at,
        tmat_w,
        AEDConfig(kinetic_energy_ev=200.0, l_emit=0),
        np.full(4, 40.0),
        np.array([0.0, 90.0, 180.0, 270.0]),
    )
    np.testing.assert_allclose(rc4.cross_section, rc4.cross_section[0], rtol=1e-13)

    curves = []
    for sc in (
        SolverConfig(algorithm=MSAlgorithm.MI),
        SolverConfig(algorithm=MSAlgorithm.SM, scattering_order=25),
        SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=25),
        SolverConfig(algorithm=MSAlgorithm.CE, ce_group_size=5),
    ):
        res = run_aed(
            clu,
            at,
            tmat_w,
            AEDConfig(kinetic_energy_ev=200.0, l_emit=0, solver=sc),
            np.array([0.0, 35.0]),
            np.array([0.0, 0.0]),
        )
        curves.append(res.cross_section)
    for c in curves[1:]:
        np.testing.assert_allclose(c, curves[0], rtol=1e-11)

    # 3) End-to-end pure F2008+ scan_aed_theta
    e2e = scan_aed_theta(
        clu,
        AEDConfig(
            kinetic_energy_ev=300.0, l_emit=0, tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4)
        ),
        np.array([0.0, 30.0]),
        lmaxt_override=4,
    )
    assert e2e.cross_section.shape == (2,) and np.all(e2e.cross_section > 0.0)
