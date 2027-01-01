"""Tests for v0.0.34: PotentialCache, native E<=0 Dirac, Block-Arnoldi EIG, zero caller conj."""

from __future__ import annotations

import time

import numpy as np
from ase.build import bulk
from scipy.linalg import eigvals

from msspec import (
    Cluster,
    EIGConfig,
    ExchangeCorrelation,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    PotentialCache,
    SolverConfig,
    TMatrixConfig,
    hemispherical_cluster,
    run_eig,
    run_ped_dirac_from_atoms,
)
from msspec.phagen import (
    compute_dirac_magnetic_potential_and_tmatrix,
    compute_dirac_potential_and_tmatrix,
    compute_potential_and_tmatrix,
)
from msspec.phagen_bridge import TMatrixData


def _small_fe_cluster() -> Cluster:
    return hemispherical_cluster(bulk("Fe", "bcc", a=2.87), radius=3.0)


def _small_cu_cluster() -> Cluster:
    return hemispherical_cluster(bulk("Cu", "fcc", a=3.615), radius=3.0)


def test_potential_cache_bit_exact_and_speedup() -> None:
    """Two-stage PotentialCache matches one-shot phagen < 1e-14 and speeds up scans."""
    clu = _small_cu_cluster()
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=120.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="non_relativistic"),
        tmatrix=TMatrixConfig(
            lmaxt=4,
            lmax_mode="imposed",
            exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX,
        ),
    )

    ref_s = compute_potential_and_tmatrix(clu, cfg, lmaxt_override=4)
    with PotentialCache(clu, cfg, lmaxt_override=4) as cache:
        got_s = cache.eval_scalar(120.0, lmaxt_override=4)
    assert got_s.tmatrix.tl.shape != (0, 0)
    np.testing.assert_allclose(got_s.tmatrix.tl, ref_s.tmatrix.tl, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(got_s.radial.regular, ref_s.radial.regular, rtol=1e-14, atol=1e-14)
    assert abs(got_s.tmatrix.k_wave - ref_s.tmatrix.k_wave) < 1e-14
    assert cache.closed

    # Dirac magnetic parity (including +phi_m_rad without caller conjugation)
    fe_clu = _small_fe_cluster()
    fe_cfg = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=8.0,
        muffin_tin=MuffinTinConfig(
            relativistic_mode="dirac",
            b_xc_ev={"Fe": 1.8},
            mag_direction_deg=(45.0, 35.0),
        ),
        tmatrix=TMatrixConfig(
            lmaxt=3,
            lmax_mode="imposed",
            exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX,
        ),
    )
    _, _, ref_m = compute_dirac_magnetic_potential_and_tmatrix(fe_clu, fe_cfg, lmaxt_override=3)
    with PotentialCache(fe_clu, fe_cfg, lmaxt_override=3) as fe_cache:
        _, _, got_m = fe_cache.eval_dirac(8.0, lmaxt_override=3, magnetic=True)
    assert ref_m.t_mat_mag is not None and got_m.t_mat_mag is not None
    assert ref_m.irreg_mag is not None and got_m.irreg_mag is not None
    np.testing.assert_allclose(got_m.t_mat_mag, ref_m.t_mat_mag, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(got_m.irreg_mag, ref_m.irreg_mag, rtol=1e-14, atol=1e-14)

    # Non-magnetic Dirac parity
    fe_nm = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=12.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
    )
    _, _, ref_d = compute_dirac_potential_and_tmatrix(fe_clu, fe_nm, lmaxt_override=3)
    with PotentialCache(fe_clu, fe_nm, lmaxt_override=3) as nm_cache:
        _, _, got_d = nm_cache.eval_dirac(12.0, lmaxt_override=3, magnetic=False)
    np.testing.assert_allclose(got_d.tl_kappa, ref_d.tl_kappa, rtol=1e-14, atol=1e-14)

    # Speedup check: 10 energies via cache vs one-shot
    energies = np.linspace(5.0, 20.0, 10)
    t0 = time.perf_counter()
    for e_ev in energies:
        cfg_e = PEDConfig(
            level="2p",
            kinetic_energy_ev=float(e_ev),
            muffin_tin=MuffinTinConfig(relativistic_mode="non_relativistic"),
            tmatrix=TMatrixConfig(lmaxt=3, lmax_mode="imposed"),
        )
        _ = compute_potential_and_tmatrix(clu, cfg_e, lmaxt_override=3)
    dt_oneshot = time.perf_counter() - t0

    t1 = time.perf_counter()
    with PotentialCache(clu, cfg, lmaxt_override=3) as sc_cache:
        for e_ev in energies:
            _ = sc_cache.eval_scalar(float(e_ev), lmaxt_override=3)
    dt_cached = time.perf_counter() - t1
    assert dt_cached < dt_oneshot, (
        f"Expected cached speedup: cached={dt_cached:.3f}s vs oneshot={dt_oneshot:.3f}s"
    )


def test_native_below_vacuum_dirac_continuity() -> None:
    """Dirac eval supports native E_k <= 0 smoothly across [-2, -0.5, 0, 0.5, 2] eV."""
    fe_clu = _small_fe_cluster()
    cfg = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=2.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        tmatrix=TMatrixConfig(
            lmaxt=3,
            lmax_mode="imposed",
            exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX,
        ),
    )
    energies = [-2.0, -0.5, 0.0, 0.5, 2.0]
    k_vals = []
    t_vals = []
    with PotentialCache(fe_clu, cfg, lmaxt_override=3) as cache:
        for e_ev in energies:
            _, _, dmat = cache.eval_dirac(e_ev, lmaxt_override=3, magnetic=False)
            assert np.isfinite(dmat.k_wave.real) and np.isfinite(dmat.k_wave.imag)
            assert np.all(np.isfinite(dmat.tl_kappa))
            k_vals.append(dmat.k_wave)
            t_vals.append(dmat.tl_kappa[0, 0])
    # Monotonic progression of Re(k) across vacuum zero
    assert np.all(np.diff([k.real for k in k_vals]) > 0.0)


def test_block_arnoldi_eig_matches_dense_zgeev_on_symmetric_cluster() -> None:
    """Block-Arnoldi EIG matches dense eigenvalues < 1e-8 on symmetric cluster."""
    from msspec._capi import get_capi
    from msspec.math import sph_hankel1, ylm_all

    # Build a small high-symmetry O_h 7-atom cluster (center + 6 axis neighbors)
    a = 2.5
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [a, 0.0, 0.0],
            [-a, 0.0, 0.0],
            [0.0, a, 0.0],
            [0.0, -a, 0.0],
            [0.0, 0.0, a],
            [0.0, 0.0, -a],
        ],
        dtype=np.float64,
    )
    from ase import Atoms

    clu = Cluster(atoms=Atoms("Cu7", positions=coords), absorber=0)
    atypes = np.ones(7, dtype=np.int32)
    k_wave = 3.0 - 0.15j
    tl = np.asfortranarray(np.array([[0.35 + 0.12j]], dtype=np.complex128))
    tmat = TMatrixData(
        k_wave=k_wave,
        lmax_type=np.array([0], dtype=np.int32),
        tl=tl,
        n_types=1,
        lmax_global=0,
    )

    # Exact s-wave T*G matrix matching spec_propagator.f90:
    # G_ij = exp(-k_im * r_ij) * i * h0^(1)(k_re * r_ij)
    _ = (get_capi, ylm_all)
    n = len(clu)
    tg = np.zeros((n, n), dtype=np.complex128)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            r = float(np.linalg.norm(coords[i] - coords[j]))
            h0 = sph_hankel1(0, complex(k_wave.real * r, 0.0))[0]
            tg[i, j] = np.exp(-k_wave.imag * r) * 1j * h0 * tl[0, 0]
    rho_ref = float(np.max(np.abs(eigvals(tg))))

    res_arn = run_eig(clu, atypes, tmat, EIGConfig(method="arnoldi", tol=1e-12, max_iter=100))
    assert res_arn.converged
    np.testing.assert_allclose(res_arn.spectral_radius, rho_ref, rtol=1e-8)


def test_magnetic_dirac_ped_azimuth_no_caller_conj() -> None:
    """End-to-end magnetic Dirac SP-PED works with +phi_m_rad directly (no caller conj)."""
    fe_clu = _small_fe_cluster()
    cfg = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=12.0,
        muffin_tin=MuffinTinConfig(
            relativistic_mode="dirac",
            b_xc_ev={"Fe": 1.8},
            mag_direction_deg=(60.0, 25.0),
        ),
        tmatrix=TMatrixConfig(lmaxt=2, lmax_mode="imposed"),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    res = run_ped_dirac_from_atoms(
        fe_clu, cfg, np.array([0.0, 30.0]), np.array([0.0, 45.0]), lmaxt_override=2
    )
    assert np.all(np.isfinite(res.cross_section))
    assert np.all(res.cross_section > 0.0)
    assert res.spin_polarization is not None
    assert np.all(np.isfinite(res.spin_polarization))
