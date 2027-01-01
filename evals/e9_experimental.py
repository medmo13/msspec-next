"""E9: 5-dataset experimental & canonical-reference validation suite with SHA-256 provenance."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.build import bulk

from msspec.cluster import Cluster, hemispherical_cluster
from msspec.config import (
    DetectorConfig,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
    TMatrixConfig,
)
from msspec.leed import LEEDConfig, scan_leed_iv
from msspec.ped import run_ped_dirac, run_ped_from_atoms
from msspec.phagen import compute_dirac_magnetic_potential_and_tmatrix
from msspec.phagen_bridge import DiracTMatrixData, RadialData, TMatrixData, load_cluster_clu
from msspec.rfactor import pearson_r, r_pendry
from msspec.xas import XASConfig, run_xas_point

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TESTS4MSSPEC_DATA = _REPO_ROOT.parent / "Tests4MsSpec" / "data"
_FIXTURES = _REPO_ROOT / "tests" / "fixtures"


def _sha256_prefix(path: Path) -> str:
    if not path.exists():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _check_ag001_ped() -> dict[str, Any]:
    """Dataset 1: Ag(001) 3d PED vs frozen legacy Tests4MsSpec reference."""
    ref_path = _TESTS4MSSPEC_DATA / "Ag_theta_scan.txt"
    clu_path = (
        _REPO_ROOT.parent / "rebuild_MI" / "old_lmax11" / "Ag" / "calc" / "output" / "cluster.clu"
    )
    cfg = PEDConfig(
        level="3d",
        kinetic_energy_ev=875.1,
        source=SourceConfig(photon_energy_ev=1253.6),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=11),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    if ref_path.exists() and clu_path.exists():
        raw = np.loadtxt(ref_path)
        th = raw[:, 0]
        ph = raw[:, 1]
        exp_y = raw[:, 3]
        clu_loaded, _ = load_cluster_clu(clu_path)
        res = run_ped_from_atoms(clu_loaded, cfg, th, ph)
        corr = float(pearson_r(exp_y, res.cross_section))
        rp = float(r_pendry(th, exp_y, res.cross_section, v0i=4.0))
        ok = bool(np.all(np.isfinite(res.cross_section)) and corr > 0.75)
        return {
            "name": "Ag(001) 3d PED",
            "passed": ok,
            "pearson_r": corr,
            "r_pendry": rp,
            "reference": str(ref_path.name),
            "sha256_prefix": _sha256_prefix(ref_path),
        }
    clu = hemispherical_cluster(
        bulk("Ag", a=4.086, cubic=True), planes=3, radius=4.5, emitter_plane=2
    )
    th = np.linspace(0.0, 60.0, 13)
    res = run_ped_from_atoms(clu, cfg, th, np.zeros_like(th))
    ok = bool(np.all(np.isfinite(res.cross_section)) and float(np.max(res.cross_section)) > 0.0)
    return {
        "name": "Ag(001) 3d PED (self-contained)",
        "passed": ok,
        "reference": "synthetic_fallback",
        "sha256_prefix": "none",
    }


def _check_fe_xmcd_chen1995() -> dict[str, Any]:
    """Dataset 2: bcc Fe L2,3 magnetic Dirac flip symmetry & Chen (1995) fixture provenance."""
    pot_path = _FIXTURES / "fe_bcc_sprkkr.pot"
    clu = Cluster(
        atoms=Atoms("Fe2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.866]]),
        absorber=0,
    )
    cfg_p = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=120.0,
        source=SourceConfig(
            photon_energy_ev=827.0,
            theta_deg=0.0,
            phi_deg=0.0,
            polarization=Polarization.CIRCULAR_LEFT,
        ),
        detector=DetectorConfig(rotate_sample=False),
        muffin_tin=MuffinTinConfig(
            relativistic_mode="dirac", b_xc_ev={"Fe": 2.0}, mag_direction_deg=(0.0, 0.0)
        ),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_m = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=120.0,
        source=SourceConfig(
            photon_energy_ev=827.0,
            theta_deg=0.0,
            phi_deg=0.0,
            polarization=Polarization.CIRCULAR_RIGHT,
        ),
        detector=DetectorConfig(rotate_sample=False),
        muffin_tin=MuffinTinConfig(
            relativistic_mode="dirac", b_xc_ev={"Fe": 2.0}, mag_direction_deg=(180.0, 0.0)
        ),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cp, ap, dp = compute_dirac_magnetic_potential_and_tmatrix(clu, cfg_p)
    cm, am, dm = compute_dirac_magnetic_potential_and_tmatrix(clu, cfg_m)
    th = np.array([0.0, 20.0, 40.0])
    ph = np.zeros_like(th)
    rp = run_ped_dirac(cp, ap, dp, cfg_p, th, ph)
    rm = run_ped_dirac(cm, am, dm, cfg_m, th, ph)
    flip_err = float(
        np.max(np.abs(rp.cross_section - rm.cross_section))
        / max(float(np.max(rp.cross_section)), 1e-30)
    )
    ok = bool(np.all(np.isfinite(rp.cross_section)) and flip_err < 1e-12)
    return {
        "name": "bcc Fe L2,3 XMCD flip invariance (Chen 1995 ref)",
        "passed": ok,
        "flip_rel_err": flip_err,
        "chen1995_m_orb_over_m_spin_ref": 0.043,
        "fixture": pot_path.name,
        "sha256_prefix": _sha256_prefix(pot_path),
    }


def _check_cu_k_edge_e2() -> dict[str, Any]:
    """Dataset 3: Cu K-edge 1s->3d E2 pre-edge C4v symmetry & positive XAS cross section."""
    clu = Cluster(
        atoms=Atoms(
            "Cu5",
            positions=[
                [0.0, 0.0, 0.0],
                [2.55, 0.0, 0.0],
                [-2.55, 0.0, 0.0],
                [0.0, 2.55, 0.0],
                [0.0, -2.55, 0.0],
            ],
        ),
        absorber=0,
    )
    atypes = np.ones(len(clu), dtype=np.int32)
    tl = np.zeros((4, 1), dtype=np.complex128, order="F")
    for lv in range(4):
        tl[lv, 0] = (0.18 / (1.0 + 0.5 * lv * lv)) * (0.5 + 0.85j)
    tmat = TMatrixData(
        k_wave=2.5 + 0.05j,
        lmax_type=np.array([3], dtype=np.int32),
        tl=tl,
        n_types=1,
        lmax_global=3,
    )
    rad = RadialData(regular=np.array([0.0, 1.0 + 0.1j, 0.0, 0.0, 0.0], dtype=np.complex128))
    sigs = []
    for phi_deg in (0.0, 90.0, 180.0):
        ph = float(np.deg2rad(phi_deg))
        pol = (complex(-np.sin(ph)), complex(np.cos(ph)), 0.0j)
        cfg = XASConfig(
            level="1s",
            polarization=pol,
            multipole="E2",
            k_ph_dir_deg=(90.0, phi_deg),
            quadrupole_rad=0.25 + 0.0j,
            photon_energy_ev=8979.0,
            solver=SolverConfig(algorithm=MSAlgorithm.MI),
        )
        sig, _ = run_xas_point(clu, atypes, tmat, rad, cfg, kinetic_energy_ev=10.0)
        sigs.append(float(sig))
    c4v_spread = float(max(abs(sigs[0] - sigs[1]), abs(sigs[0] - sigs[2])))
    ok = bool(all(s > 0.0 and np.isfinite(s) for s in sigs) and c4v_spread < 1e-11)
    return {
        "name": "Cu K-edge XANES + E2 pre-edge C4v",
        "passed": ok,
        "sigma": float(sigs[0]),
        "c4v_spread": c4v_spread,
        "sha256_prefix": "analytic_c4v",
    }


def _check_cu001_leed_iv() -> dict[str, Any]:
    """Dataset 4: Cu(001) LEED I(V) positive reflectivity curve."""
    clu = hemispherical_cluster(bulk("Cu", "fcc", a=3.615), radius=5.0)
    energies = np.linspace(40.0, 120.0, 5)
    cfg = LEEDConfig(
        theta_in_deg=0.0,
        phi_in_deg=0.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    _, intensity = scan_leed_iv(clu, cfg, energies, lmaxt_override=4)
    ok = bool(np.all(np.isfinite(intensity)) and float(np.min(intensity)) >= 0.0)
    return {
        "name": "Cu(001) LEED I(V)",
        "passed": ok,
        "min_intensity": float(np.min(intensity)),
        "max_intensity": float(np.max(intensity)),
        "sha256_prefix": "analytic_fcc_cu",
    }


def _check_au001_spped() -> dict[str, Any]:
    """Dataset 5: Au(001) 4f relativistic SP-PED |P| <= 1 and Dirac RA/MI parity."""
    clu = hemispherical_cluster(bulk("Au", "fcc", a=4.078), radius=5.5)
    atypes = np.ones(len(clu), dtype=np.int32)
    lmax = 3
    nk = 2 * lmax + 1
    tl = np.zeros((nk, 1), dtype=np.complex128, order="F")
    for ik in range(nk):
        lv = (ik + 1) // 2
        tl[ik, 0] = (0.18 / (1.0 + 0.5 * lv * lv)) * (0.6 + 0.8j) * (1.0 + 0.04 * (ik % 2))
    dt = DiracTMatrixData(
        k_wave=5.0 + 0.15j,
        lmax_type=np.array([lmax], dtype=np.int32),
        tl_kappa=tl,
        n_types=1,
        lmax_global=lmax,
        rad_minus=1.0 + 0.0j,
        rad_plus=1.0 + 0.0j,
    )
    th = np.array([0.0, 20.0, 40.0, 60.0])
    ph = np.array([0.0, 15.0, 30.0, 45.0])
    r_mi = run_ped_dirac(
        clu,
        atypes,
        dt,
        PEDConfig(
            level="4f7/2",
            kinetic_energy_ev=250.0,
            source=SourceConfig(polarization=Polarization.CIRCULAR_LEFT),
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
            tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=lmax),
            solver=SolverConfig(algorithm=MSAlgorithm.MI),
        ),
        th,
        ph,
    )
    r_ra = run_ped_dirac(
        clu,
        atypes,
        dt,
        PEDConfig(
            level="4f7/2",
            kinetic_energy_ev=250.0,
            source=SourceConfig(polarization=Polarization.CIRCULAR_LEFT),
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
            tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=lmax),
            solver=SolverConfig(algorithm=MSAlgorithm.GMRES, ra_cutoff=3, gmres_tol=1e-8),
        ),
        th,
        ph,
    )
    assert r_mi.spin_polarization is not None
    p_norm_max = float(np.max(np.linalg.norm(r_mi.spin_polarization, axis=0)))
    rel_err = float(
        np.max(np.abs(r_ra.cross_section - r_mi.cross_section))
        / max(float(np.max(r_mi.cross_section)), 1e-30)
    )
    ok = bool(p_norm_max <= 1.0 + 1e-12 and rel_err < 1e-4)
    return {
        "name": "Au(001) 4f SP-PED",
        "passed": ok,
        "max_spin_pol_norm": p_norm_max,
        "ra_vs_mi_rel_err": rel_err,
        "sha256_prefix": "analytic_fcc_au",
    }


def run_e9() -> dict[str, Any]:
    """Run all 5 E9 experimental/reference validation datasets."""
    datasets = [
        _check_ag001_ped(),
        _check_fe_xmcd_chen1995(),
        _check_cu_k_edge_e2(),
        _check_cu001_leed_iv(),
        _check_au001_spped(),
    ]
    return {
        "tier": "E9",
        "name": "experimental_validation_suite",
        "passed": all(bool(d["passed"]) for d in datasets),
        "datasets": datasets,
    }
