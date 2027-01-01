"""Tests verifying all previously fail-fast options and AEDConfig.vibrations (v0.0.29+)."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from msspec.aed import AEDConfig, run_aed
from msspec.cluster import Cluster
from msspec.config import (
    DetectorConfig,
    ExchangeCorrelation,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    SolverConfig,
    TMatrixConfig,
    VibrationalConfig,
    average_tmatrix_debye_waller,
    debye_mean_square_displacement,
)
from msspec.ped import run_ped, run_ped_dirac
from msspec.phagen import (
    compute_dirac_magnetic_potential_and_tmatrix,
    compute_dirac_potential_and_tmatrix,
    compute_potential_and_tmatrix,
)
from msspec.xas import XASConfig, run_xas_dirac_point, run_xmcd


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


def test_mt_radius_and_mt_radius_scale_wired() -> None:
    """Cluster.mt_radius and mt_radius_scale modify computed T-matrix elements."""
    cu = _fcc_cu_13()
    cfg = PEDConfig("2p", 300.0, tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4))
    b_def = compute_potential_and_tmatrix(cu, cfg, lmaxt_override=4)

    cu_r = cu.copy()
    cu_r.mt_radius = np.full(len(cu), 1.0, dtype=np.float64)
    b_r = compute_potential_and_tmatrix(cu_r, cfg, lmaxt_override=4)
    assert np.all(np.isfinite(b_r.tmatrix.tl))
    assert float(np.max(np.abs(b_r.tmatrix.tl - b_def.tmatrix.tl))) > 1e-3
    assert b_r.cluster.mt_radius is not None

    cu_s = cu.copy()
    cu_s.mt_radius_scale = np.full(len(cu), 0.85, dtype=np.float64)
    b_s = compute_potential_and_tmatrix(cu_s, cfg, lmaxt_override=4)
    assert np.all(np.isfinite(b_s.tmatrix.tl))
    assert float(np.max(np.abs(b_s.tmatrix.tl - b_def.tmatrix.tl))) > 1e-3
    assert b_s.cluster.mt_radius_scale is not None


def test_forward_and_backward_angle_cones_filter_scatterers() -> None:
    """Tight forward/backward angle cones remove non-aligned scatterers cleanly."""
    cu = _fcc_cu_13()
    cfg = PEDConfig("2p", 400.0, tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4))
    b = compute_potential_and_tmatrix(cu, cfg, lmaxt_override=4)
    th = np.array([0.0, 20.0, 45.0])
    ph = np.zeros(3)

    r_full = run_ped(b.cluster, b.atom_types_1based, b.tmatrix, b.radial, cfg, th, ph)
    clu_cone = b.cluster.copy()
    clu_cone.forward_angle = np.full(len(cu), 5.0, dtype=np.float64)
    clu_cone.backward_angle = np.full(len(cu), 5.0, dtype=np.float64)
    r_cone = run_ped(clu_cone, b.atom_types_1based, b.tmatrix, b.radial, cfg, th, ph)
    assert np.all(np.isfinite(r_cone.cross_section))
    assert float(np.linalg.norm(r_cone.cross_section - r_full.cross_section)) > 1e-5

    # Dirac path also honors angular cones
    cfg_d = PEDConfig(
        "2p3/2",
        400.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4),
    )
    c_d, g_d, dm = compute_dirac_potential_and_tmatrix(cu, cfg_d, lmaxt_override=4)
    r_d_full = run_ped_dirac(c_d, g_d, dm, cfg_d, th, ph)
    c_d_cone = c_d.copy()
    c_d_cone.forward_angle = np.full(len(cu), 5.0, dtype=np.float64)
    r_d_cone = run_ped_dirac(c_d_cone, g_d, dm, cfg_d, th, ph)
    assert float(np.linalg.norm(r_d_cone.cross_section - r_d_full.cross_section)) > 1e-6


def test_per_atom_ra_cutoff_and_damping() -> None:
    """Cluster.ra_cutoff dispatches matrix-free RA and ra_cutoff_damping attenuates high orders."""
    cu = _fcc_cu_13()
    th = np.array([0.0, 25.0, 45.0])
    ph = np.zeros(3)
    cfg_ra = PEDConfig(
        "2p",
        400.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=5),
        solver=SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=2, ra_cutoff=2),
    )
    b = compute_potential_and_tmatrix(cu, cfg_ra, lmaxt_override=5)
    r_ra2 = run_ped(b.cluster, b.atom_types_1based, b.tmatrix, b.radial, cfg_ra, th, ph)

    # Set ra_cutoff=0 on solver, activate via per-atom array -> matches ra_cutoff=2
    cfg_atom = PEDConfig(
        "2p",
        400.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=5),
        solver=SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=2, ra_cutoff=0),
    )
    clu_ra = b.cluster.copy()
    clu_ra.ra_cutoff = np.full(len(cu), 2, dtype=np.int32)
    r_atom = run_ped(clu_ra, b.atom_types_1based, b.tmatrix, b.radial, cfg_atom, th, ph)
    np.testing.assert_allclose(r_atom.cross_section, r_ra2.cross_section, rtol=1e-12)

    cfg_damp = PEDConfig(
        "2p",
        400.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=5),
        solver=SolverConfig(
            algorithm=MSAlgorithm.SE, scattering_order=2, ra_cutoff=2, ra_cutoff_damping=0.5
        ),
    )
    r_damp = run_ped(b.cluster, b.atom_types_1based, b.tmatrix, b.radial, cfg_damp, th, ph)
    assert np.all(np.isfinite(r_damp.cross_section))
    assert float(np.linalg.norm(r_damp.cross_section - r_ra2.cross_section)) > 1e-5


def test_detector_average_sampling_quadrature() -> None:
    """DetectorConfig.average_sampling runs concentric-ring quadrature for low/medium/high."""
    cu = _fcc_cu_13()
    th = np.array([15.0, 45.0])
    ph = np.zeros(2)
    cfg_raw = PEDConfig("2p", 400.0, tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4))
    b = compute_potential_and_tmatrix(cu, cfg_raw, lmaxt_override=4)
    r_raw = run_ped(b.cluster, b.atom_types_1based, b.tmatrix, b.radial, cfg_raw, th, ph)

    outs = {}
    for lvl in ("low", "medium", "high"):
        cfg_q = PEDConfig(
            "2p",
            400.0,
            tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4),
            detector=DetectorConfig(angular_acceptance_deg=8.0, average_sampling=lvl),
        )
        r_q = run_ped(b.cluster, b.atom_types_1based, b.tmatrix, b.radial, cfg_q, th, ph)
        assert r_q.cross_section.shape == th.shape
        assert np.all(np.isfinite(r_q.cross_section))
        outs[lvl] = r_q.cross_section
    assert float(np.linalg.norm(outs["low"] - r_raw.cross_section)) > 1e-5
    # Medium and high quadratures converge closely
    assert float(np.linalg.norm(outs["medium"] - outs["high"])) < float(
        np.linalg.norm(outs["low"] - r_raw.cross_section)
    )


def test_vibration_scaling_averaged_tl_and_aed_vibrations() -> None:
    """vibration_scaling, averaged_tl (DWSPH), and AEDConfig.vibrations work consistently."""
    cu = _fcc_cu_13()
    th = np.array([0.0, 22.5, 45.0])
    ph = np.zeros(3)
    cfg_base = PEDConfig("2p", 400.0, tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4))
    b = compute_potential_and_tmatrix(cu, cfg_base, lmaxt_override=4)

    # Zero-vibration limit of average_tmatrix_debye_waller is exact identity
    t_id = average_tmatrix_debye_waller(
        b.tmatrix.tl, b.tmatrix.lmax_type, b.tmatrix.k_wave, np.zeros(b.tmatrix.n_types)
    )
    np.testing.assert_allclose(t_id, b.tmatrix.tl, atol=0.0, rtol=0.0)

    # Nonzero vibration damps diagonal magnitude
    msd = debye_mean_square_displacement([29], 293.0, 343.0)[0]
    t_avg = average_tmatrix_debye_waller(
        b.tmatrix.tl, b.tmatrix.lmax_type, b.tmatrix.k_wave, np.full(b.tmatrix.n_types, msd)
    )
    assert np.all(np.isfinite(t_avg))
    assert float(np.linalg.norm(t_avg)) < float(np.linalg.norm(b.tmatrix.tl))

    # vibration_scaling=0.0 recovers zero-vibration curve identically
    cfg_s0 = PEDConfig(
        "2p",
        400.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4),
        vibrations=VibrationalConfig(use_debye_model=True, vibration_scaling=0.0),
    )
    r_base = run_ped(b.cluster, b.atom_types_1based, b.tmatrix, b.radial, cfg_base, th, ph)
    r_s0 = run_ped(b.cluster, b.atom_types_1based, b.tmatrix, b.radial, cfg_s0, th, ph)
    np.testing.assert_allclose(r_s0.cross_section, r_base.cross_section, rtol=1e-12)

    cfg_avg = PEDConfig(
        "2p",
        400.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4),
        vibrations=VibrationalConfig(mode="averaged_tl", use_debye_model=True, temperature_k=293.0),
    )
    r_avg = run_ped(b.cluster, b.atom_types_1based, b.tmatrix, b.radial, cfg_avg, th, ph)
    assert np.all(np.isfinite(r_avg.cross_section))
    assert float(np.linalg.norm(r_avg.cross_section - r_base.cross_section)) > 1e-5

    # AEDConfig.vibrations damps AED cleanly
    aed_off = AEDConfig(
        kinetic_energy_ev=400.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4),
        vibrations=VibrationalConfig(mode="off"),
    )
    aed_on = AEDConfig(
        kinetic_energy_ev=400.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4),
        vibrations=VibrationalConfig(
            use_debye_model=True, temperature_k=293.0, debye_temperature_k=343.0
        ),
    )
    ra_off = run_aed(b.cluster, b.atom_types_1based, b.tmatrix, aed_off, th, ph)
    ra_on = run_aed(b.cluster, b.atom_types_1based, b.tmatrix, aed_on, th, ph)
    assert float(np.linalg.norm(ra_on.cross_section - ra_off.cross_section)) > 1e-5

    with pytest.raises(ValueError, match="vibration_scaling"):
        VibrationalConfig(vibration_scaling=-0.1)


def _bcc_fe_9() -> Cluster:
    a = 2.866
    h = 0.5 * a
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


def test_magnetic_dirac_irreg_hl_complex_xmcd_positivity_and_rotation() -> None:
    """Spin-polarized irreg_mag is PD, yields warning-free positive HL_COMPLEX XMCD, & rotates."""
    import warnings

    fe = _bcc_fe_9()
    # 1. Im_H(irreg_mag[8:18, 8:18]) is symmetric and strictly positive-definite (5 & 50 eV)
    for xc in (
        ExchangeCorrelation.HEDIN_LUNDQVIST_REAL,
        ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX,
    ):
        for e_ev in (5.0, 50.0):
            cfg = PEDConfig(
                level="2p3/2",
                kinetic_energy_ev=e_ev,
                muffin_tin=MuffinTinConfig(relativistic_mode="dirac", b_xc_ev={"Fe": 1.0}),
                tmatrix=TMatrixConfig(exchange_correlation=xc, lmax_mode="imposed", lmaxt=3),
            )
            _, _, dm = compute_dirac_magnetic_potential_and_tmatrix(fe, cfg, lmaxt_override=3)
            assert dm.irreg_mag is not None
            block = dm.irreg_mag[8:18, 8:18]
            np.testing.assert_allclose(block, block.T, atol=1e-12, rtol=1e-12)
            im_h = (block - block.conj().T) / (2.0j)
            min_eig = float(np.min(np.linalg.eigvalsh(im_h)))
            assert min_eig > 0.0, f"Non-PD Im_H(irreg_mag) at {xc}, {e_ev} eV: min_eig={min_eig}"

    # 2. bcc Fe L3 & L2 HL_COMPLEX radial LSDA XMCD strictly positive, zero warnings, exact flip
    energies = np.array([2.0, 5.0, 15.0, 50.0, 120.0])
    tm_cx = TMatrixConfig(
        exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX,
        lmax_mode="imposed",
        lmaxt=3,
    )
    for level in ("2p3/2", "2p1/2"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            xp = run_xmcd(
                fe,
                XASConfig(
                    level=level,
                    muffin_tin=MuffinTinConfig(
                        relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": 2.2}
                    ),
                    tmatrix=tm_cx,
                ),
                energies,
                lmaxt_override=3,
            )
            xm = run_xmcd(
                fe,
                XASConfig(
                    level=level,
                    muffin_tin=MuffinTinConfig(
                        relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": -2.2}
                    ),
                    tmatrix=tm_cx,
                ),
                energies,
                lmaxt_override=3,
            )
        neg_warns = [w for w in caught if "negative" in str(w.message).lower()]
        assert not neg_warns, f"Unexpected negative-XAS warning for {level}: {neg_warns}"
        assert float(np.min(xp.sigma_plus)) > 0.0
        assert float(np.min(xp.sigma_minus)) > 0.0
        flip_err = float(np.max(np.abs(xp.xmcd + xm.xmcd)) / np.max(np.abs(xp.xas_avg)))
        assert flip_err < 1e-13, f"XMCD flip error too large for {level}: {flip_err:.3e}"

    # 3. Non-collinear (theta_m, phi_m) rotation invariance on isotropic HL_COMPLEX XAS w/ irreg_mag
    th_deg, ph_deg = 41.0, 33.0
    ct, st = np.cos(np.deg2rad(th_deg)), np.sin(np.deg2rad(th_deg))
    cp, sp = np.cos(np.deg2rad(ph_deg)), np.sin(np.deg2rad(ph_deg))
    rot = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]]) @ np.array(
        [[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]]
    )
    fe_rot = Cluster(
        atoms=Atoms(symbols=["Fe"] * 9, positions=fe.atoms.positions @ rot.T), absorber=0
    )
    pc_z = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=50.0,
        muffin_tin=MuffinTinConfig(
            relativistic_mode="dirac", b_xc_ev={"Fe": 1.5}, mag_direction_deg=(0.0, 0.0)
        ),
        tmatrix=tm_cx,
    )
    pc_r = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=50.0,
        muffin_tin=MuffinTinConfig(
            relativistic_mode="dirac",
            b_xc_ev={"Fe": 1.5},
            mag_direction_deg=(th_deg, ph_deg),
        ),
        tmatrix=tm_cx,
    )
    cz, gz, dz = compute_dirac_magnetic_potential_and_tmatrix(fe, pc_z, lmaxt_override=3)
    cr, gr, dr = compute_dirac_magnetic_potential_and_tmatrix(fe_rot, pc_r, lmaxt_override=3)
    sz = run_xas_dirac_point(
        cz, gz, dz, XASConfig(level="2p3/2", polarization="isotropic", tmatrix=tm_cx), 50.0
    )
    sr = run_xas_dirac_point(
        cr, gr, dr, XASConfig(level="2p3/2", polarization="isotropic", tmatrix=tm_cx), 50.0
    )
    np.testing.assert_allclose(sr, sz, rtol=1e-10, atol=1e-12)
