"""Unit tests for high-level scan builders, multi-emitter sums, broadening, and empty spheres."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk

from msspec import (
    Cluster,
    EnergyScanResult,
    PEDResult,
    add_empty_spheres,
    hemispherical_cluster,
    run_ped_multi_emitter,
    scan_energy,
    scan_phi,
    scan_stereogram,
    scan_theta,
)
from msspec.config import DetectorConfig, PEDConfig, TMatrixConfig
from msspec.ped import run_ped_from_atoms


def _tiny_mgo_cluster() -> Cluster:
    atoms = Atoms(
        symbols=["Mg", "O", "O", "O", "O"],
        positions=[
            [0.0, 0.0, 0.0],
            [2.105, 0.0, 0.0],
            [-2.105, 0.0, 0.0],
            [0.0, 2.105, 0.0],
            [0.0, -2.105, 0.0],
        ],
    )
    return Cluster(atoms=atoms, absorber=0, mean_square_vibration=np.zeros(5))


def test_scan_theta_phi_and_stereogram() -> None:
    clu = _tiny_mgo_cluster()
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=500.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=5),
    )
    res_th = scan_theta(clu, cfg, np.array([0.0, 20.0, 40.0]), phi_deg=15.0, lmaxt_override=5)
    assert res_th.cross_section.shape == (3,)
    np.testing.assert_allclose(res_th.phi_deg, 15.0)
    assert np.all(res_th.cross_section > 0.0)

    res_ph = scan_phi(clu, cfg, 35.0, np.array([0.0, 90.0, 180.0]), lmaxt_override=5)
    assert res_ph.cross_section.shape == (3,)
    np.testing.assert_allclose(res_ph.theta_deg, 35.0)
    assert np.all(res_ph.cross_section > 0.0)

    res_st = scan_stereogram(clu, cfg, theta_max_deg=40.0, dtheta_deg=20.0, lmaxt_override=5)
    assert res_st.theta_deg.size > 4
    assert np.all(np.isfinite(res_st.cross_section))
    assert np.all(res_st.cross_section > 0.0)

    res_st_uni = scan_stereogram(
        clu,
        cfg,
        theta_max_deg=40.0,
        dtheta_deg=20.0,
        dphi_deg=90.0,
        equal_solid_angle=False,
        lmaxt_override=5,
    )
    # theta=0 (1 pt) + theta=20 (4 pts) + theta=40 (4 pts) = 9
    assert res_st_uni.theta_deg.size == 9


def test_scan_energy_and_hdf5_roundtrip(tmp_path: Path) -> None:
    clu = _tiny_mgo_cluster()
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=400.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=5),
    )
    escan = scan_energy(clu, cfg, [400.0, 500.0], theta_deg=10.0, phi_deg=0.0, lmaxt_override=5)
    assert escan.energies_ev.shape == (2,)
    assert escan.modulation.shape == (2,)
    assert np.all(escan.cross_section > 0.0)

    h5_path = escan.to_hdf5(tmp_path / "phd.h5")
    loaded = EnergyScanResult.from_hdf5(h5_path)
    np.testing.assert_allclose(loaded.energies_ev, escan.energies_ev)
    np.testing.assert_allclose(loaded.cross_section, escan.cross_section)
    assert loaded.theta_deg == escan.theta_deg


def test_run_ped_multi_emitter_matches_weighted_sum() -> None:
    clu1 = _tiny_mgo_cluster()
    clu2 = clu1.copy()
    clu2.atoms.positions[1, 2] = 0.25
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=500.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=5),
    )
    th = np.array([0.0, 30.0])
    ph = np.array([0.0, 0.0])
    r1 = run_ped_from_atoms(clu1, cfg, th, ph, lmaxt_override=5)
    r2 = run_ped_from_atoms(clu2, cfg, th, ph, lmaxt_override=5)
    rm = run_ped_multi_emitter([clu1, clu2], [1.0, 3.0], cfg, th, ph, lmaxt_override=5)
    expected = 0.25 * r1.cross_section + 0.75 * r2.cross_section
    np.testing.assert_allclose(rm.cross_section, expected, rtol=1e-12)
    assert rm.metadata["n_emitters"] == 2


def test_angular_acceptance_broadening() -> None:
    th = np.linspace(0.0, 60.0, 61)
    ph = np.zeros_like(th)
    uniform = PEDResult(
        theta_deg=th,
        phi_deg=ph,
        energy_ev=500.0,
        direct_signal=np.full_like(th, 2.5),
        cross_section=np.full_like(th, 3.7),
        algorithm="MI",
    )
    np.testing.assert_allclose(uniform.broaden(5.0).cross_section, 3.7, rtol=1e-14)
    assert uniform.broaden(0.0) is uniform

    spike = np.zeros_like(th)
    spike[30] = 1.0
    res_spike = PEDResult(
        theta_deg=th,
        phi_deg=ph,
        energy_ev=500.0,
        direct_signal=spike,
        cross_section=spike,
        algorithm="MI",
    )
    broad = res_spike.broaden(8.0)
    # FWHM = 8 deg -> at +/- 4 deg from center value is ~0.5 of peak
    peak = broad.cross_section[30]
    assert np.isclose(broad.cross_section[26] / peak, 0.5, atol=0.05)
    assert np.isclose(broad.cross_section[34] / peak, 0.5, atol=0.05)

    clu = _tiny_mgo_cluster()
    cfg_raw = PEDConfig(
        level="2p",
        kinetic_energy_ev=500.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=5),
        detector=DetectorConfig(angular_acceptance_deg=0.0),
    )
    cfg_b = PEDConfig(
        level="2p",
        kinetic_energy_ev=500.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=5),
        detector=DetectorConfig(angular_acceptance_deg=6.0),
    )
    raw = run_ped_from_atoms(clu, cfg_raw, th[:15], ph[:15], lmaxt_override=5)
    br = run_ped_from_atoms(clu, cfg_b, th[:15], ph[:15], lmaxt_override=5)
    assert "angular_acceptance_fwhm_deg" in br.metadata
    assert float(np.std(br.cross_section)) <= float(np.std(raw.cross_section)) + 1e-12


def test_add_empty_spheres_open_lattice() -> None:
    si_bulk = bulk("Si", "diamond", a=5.43)
    clu = hemispherical_cluster(si_bulk, planes=4, radius=5.5)
    orig_n = len(clu)
    packed = add_empty_spheres(clu, min_radius_ang=0.8, max_spheres=12, min_atom_distance_ang=1.2)
    assert packed.absorber == clu.absorber
    assert len(packed) > orig_n
    z_all = packed.atoms.get_atomic_numbers()
    assert int(np.sum(z_all == 0)) == len(packed) - orig_n

    real_pos = packed.atoms.positions[:orig_n]
    es_pos = packed.atoms.positions[orig_n:]
    for p in es_pos:
        assert float(np.min(np.linalg.norm(real_pos - p, axis=1))) >= 1.2 - 1e-9
    for i in range(len(es_pos)):
        for j in range(i + 1, len(es_pos)):
            assert float(np.linalg.norm(es_pos[i] - es_pos[j])) >= 1.6 - 1e-9
