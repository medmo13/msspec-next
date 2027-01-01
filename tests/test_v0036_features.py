"""Tests for v0.0.36: versioned JSON/HDF5 serialization and E2 / E1+E2 interference."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from ase import Atoms

from msspec import (
    AEDConfig,
    Cluster,
    EIGConfig,
    EIGResult,
    ExchangeCorrelation,
    LEEDConfig,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
    TMatrixConfig,
    XASConfig,
    XMCDSumRuleResult,
    run_xas_point,
)
from msspec.phagen_bridge import RadialData, TMatrixData


def test_all_config_json_roundtrips_schema_v1(tmp_path: Path) -> None:
    """All 5 *Config dataclasses round-trip cleanly through JSON with schema_version=1."""
    ped = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=350.0,
        muffin_tin=MuffinTinConfig(
            relativistic_mode="dirac",
            mag_direction_deg={"Fe_a": (0.0, 0.0), "Fe_b": (180.0, 0.0)},
        ),
        tmatrix=TMatrixConfig(
            exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_REAL,
            lmax_mode="imposed",
            lmaxt=6,
        ),
        source=SourceConfig(polarization=Polarization.LINEAR_QOZ),
        solver=SolverConfig(algorithm=MSAlgorithm.GMRES, renorm_omega=0.5 + 0.25j),
    )
    p_ped = tmp_path / "ped.json"
    txt = ped.to_json(p_ped)
    assert json.loads(txt)["schema_version"] == 1
    assert PEDConfig.from_json(p_ped) == ped
    assert PEDConfig.from_json(txt) == ped

    eig = EIGConfig(method="arnoldi", max_iter=120, tol=1e-11)
    assert EIGConfig.from_json(eig.to_json(tmp_path / "eig.json")) == eig

    xas = XASConfig(
        level="1s",
        polarization=(1.0 / np.sqrt(2.0), 1.0j / np.sqrt(2.0), 0.0),
        multipole="E1+E2",
        k_ph_dir_deg=(45.0, 30.0),
        quadrupole_rad=0.25 + 0.05j,
        flip_k_ph=True,
    )
    assert XASConfig.from_json(xas.to_json(tmp_path / "xas.json")) == xas

    leed = LEEDConfig(theta_in_deg=15.0, phi_in_deg=30.0, surface_attenuation=False)
    assert LEEDConfig.from_json(leed.to_json(tmp_path / "leed.json")) == leed

    aed = AEDConfig(kinetic_energy_ev=920.0, l_emit=1, amp_emit=0.8 - 0.2j)
    assert AEDConfig.from_json(aed.to_json(tmp_path / "aed.json")) == aed

    bad = json.loads(txt)
    bad["schema_version"] = 99
    with pytest.raises(ValueError, match="Unsupported schema_version"):
        PEDConfig.from_json(json.dumps(bad))


def test_hdf5_roundtrips_eig_xmcd_sum_rules_and_cluster(tmp_path: Path) -> None:
    """EIGResult, XMCDSumRuleResult, and Cluster round-trip via HDF5 w/ schema_version=1."""
    eig = EIGResult(spectral_radius=0.842, n_iter=17, converged=True, energy_ev=120.0)
    p_eig = tmp_path / "eig.h5"
    eig.to_hdf5(p_eig)
    with h5py.File(p_eig, "r") as h5:
        assert int(np.asarray(h5.attrs["msspec_schema_version"]).item()) == 1
    assert EIGResult.from_hdf5(p_eig) == eig

    sr = XMCDSumRuleResult(
        p=-0.021,
        q=0.011,
        r=2.55,
        n_holes=3.4,
        polarization_degree=1.0,
        m_orb_mu_b=0.085,
        m_spin_eff_mu_b=1.98,
        m_orb_over_m_spin=0.043,
        t_z_mu_b=-0.01,
        m_spin_mu_b=2.05,
    )
    p_sr = tmp_path / "sr.h5"
    sr.to_hdf5(p_sr)
    with h5py.File(p_sr, "r") as h5:
        assert int(np.asarray(h5.attrs["msspec_schema_version"]).item()) == 1
    assert XMCDSumRuleResult.from_hdf5(p_sr) == sr

    clu = Cluster(
        atoms=Atoms("Fe2", positions=[[0.0, 0.0, 0.0], [2.48, 0.0, 0.0]]),
        absorber=0,
        mean_square_vibration=np.array([0.005, 0.006]),
        site_labels=("Fe_a", "Fe_b"),
    )
    p_clu = tmp_path / "clu.h5"
    clu.to_hdf5(p_clu)
    with h5py.File(p_clu, "r") as h5:
        assert int(np.asarray(h5.attrs["msspec_schema_version"]).item()) == 1
    loaded = Cluster.from_hdf5(p_clu)
    assert loaded.absorber == clu.absorber
    assert loaded.site_labels == clu.site_labels
    np.testing.assert_allclose(loaded.atoms.get_positions(), clu.atoms.get_positions())
    assert loaded.mean_square_vibration is not None and clu.mean_square_vibration is not None
    np.testing.assert_allclose(loaded.mean_square_vibration, clu.mean_square_vibration)


def test_e2_pre_edge_c4v_angular_dependence() -> None:
    """1s -> 3d pre-edge pure E2 exhibits C4v 4-fold azimuthal modulation."""
    a = 2.0
    # C4v square-planar ligand cage around absorber at origin
    coords = np.array(
        [[0.0, 0.0, 0.0], [a, 0.0, 0.0], [-a, 0.0, 0.0], [0.0, a, 0.0], [0.0, -a, 0.0]],
        dtype=np.float64,
    )
    clu = Cluster(atoms=Atoms("FeO4", positions=coords), absorber=0)
    atypes = np.array([1, 2, 2, 2, 2], dtype=np.int32)
    tmat = TMatrixData(
        k_wave=2.5 + 0.05j,
        lmax_type=np.array([2, 2], dtype=np.int32),
        tl=np.asfortranarray(
            np.array(
                [
                    [0.15 + 0.25j, 0.1 + 0.15j],
                    [0.1 + 0.2j, 0.08 + 0.1j],
                    [0.2 + 0.4j, 0.15 + 0.25j],
                ],
                dtype=np.complex128,
            )
        ),
        n_types=2,
        lmax_global=2,
    )
    rad = RadialData(regular=np.array([0.0, 1.0 + 0.1j, 0.0, 0.0, 0.0], dtype=np.complex128))

    def _sig(phi_deg: float) -> float:
        ph = np.deg2rad(phi_deg)
        pol = (complex(-np.sin(ph)), complex(np.cos(ph)), 0.0j)
        cfg = XASConfig(
            level="1s",
            polarization=pol,
            multipole="E2",
            k_ph_dir_deg=(90.0, phi_deg),
            quadrupole_rad=1.0 + 0.0j,
            photon_energy_ev=7112.0,
            solver=SolverConfig(algorithm=MSAlgorithm.MI),
        )
        sig, _ = run_xas_point(clu, atypes, tmat, rad, cfg, kinetic_energy_ev=10.0)
        return sig

    s0 = _sig(0.0)
    s45 = _sig(45.0)
    s90 = _sig(90.0)
    s180 = _sig(180.0)
    assert s0 > 0.0 and s45 > 0.0
    # C4v symmetry: phi=0 == phi=90 == phi=180, while phi=45 differs strongly!
    np.testing.assert_allclose(s0, s90, rtol=1e-12)
    np.testing.assert_allclose(s0, s180, rtol=1e-12)
    assert abs(s0 - s45) / max(s0, s45) > 0.01


def test_e1_e2_interference_flips_sign_under_k_ph_reversal() -> None:
    """E1-E2 interference term in asymmetric cluster flips sign < 1e-13 under k_ph -> -k_ph."""
    # Chiral 4-atom cluster + circular polarization gives nonzero odd E1-E2 (XNCD) interference!
    coords = np.array(
        [[0.0, 0.0, 0.0], [2.1, 0.3, 0.4], [-0.4, 2.2, 0.9], [0.2, -0.5, 2.0]],
        dtype=np.float64,
    )
    clu = Cluster(atoms=Atoms("FeO3", positions=coords), absorber=0)
    atypes = np.array([1, 2, 2, 2], dtype=np.int32)
    tmat = TMatrixData(
        k_wave=3.0 + 0.05j,
        lmax_type=np.array([2, 2], dtype=np.int32),
        tl=np.asfortranarray(
            np.array(
                [[0.2 + 0.3j, 0.15 + 0.25j], [0.15 + 0.3j, 0.1 + 0.2j], [0.25 + 0.4j, 0.2 + 0.3j]],
                dtype=np.complex128,
            )
        ),
        n_types=2,
        lmax_global=2,
    )
    rad = RadialData(regular=np.array([0.0, 1.0 + 0.2j, 0.0, 0.0, 0.0], dtype=np.complex128))
    pol_circ = (-1.0 / np.sqrt(2.0), 1.0j / np.sqrt(2.0), 0.0j)

    def _run_tilted(multipole: str, flip: bool) -> float:
        cfg = XASConfig(
            level="1s",
            polarization=pol_circ,
            multipole=multipole,
            k_ph_dir_deg=(35.0, 20.0),
            quadrupole_rad=0.5 + 0.1j,
            flip_k_ph=flip,
            photon_energy_ev=7112.0,
            solver=SolverConfig(algorithm=MSAlgorithm.MI),
        )
        sig, _ = run_xas_point(clu, atypes, tmat, rad, cfg, kinetic_energy_ev=25.0)
        return sig

    s_e1 = _run_tilted("E1", False)
    s_e2 = _run_tilted("E2", False)
    s_e2_flip = _run_tilted("E2", True)
    np.testing.assert_allclose(s_e2, s_e2_flip, rtol=1e-13)

    s_p = _run_tilted("E1+E2", False)
    s_m = _run_tilted("E1+E2", True)
    # Pure E1 and pure E2 are even, so 0.5*(s_p - s_m) isolates exact odd E1-E2 interference
    int_plus = s_p - s_e1 - (0.5 * 7112.0 / 1973.269804) ** 2 * s_e2
    int_minus = s_m - s_e1 - (0.5 * 7112.0 / 1973.269804) ** 2 * s_e2_flip
    assert abs(int_plus) > 1e-10
    assert abs(int_plus + int_minus) / abs(int_plus) < 1e-13
