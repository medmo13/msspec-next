"""E3: Physics invariants and P1/P2 precision gates for libspec."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from ase import Atoms

from msspec.cluster import Cluster
from msspec.config import (
    DetectorConfig,
    EIGConfig,
    MSAlgorithm,
    MuffinTinConfig,
    ParityMode,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
    VibrationalConfig,
)
from msspec.eig import run_eig
from msspec.ped import run_ped
from msspec.phagen_bridge import (
    RadialData,
    TMatrixData,
    load_cluster_clu,
    load_tmatrix_rad,
    load_tmatrix_tl,
)
from msspec.rfactor import l2_rel_err, max_rel_err

ORACLE_ROOT = Path(__file__).resolve().parents[2] / "rebuild_MI" / "old_lmax11"


def _array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _load_mgo() -> tuple[Cluster, np.ndarray, TMatrixData, RadialData, str]:
    base = ORACLE_ROOT / "MgO"
    if base.exists():
        clu, atypes = load_cluster_clu(base / "calc/output/cluster.clu", absorber_idx=0, uj2=0.0)
        tmat = load_tmatrix_tl(base / "calc/output/tmatrix.tl")
        rad = load_tmatrix_rad(base / "calc/output/tmatrix.rad")
        return clu, atypes, tmat, rad, "rebuild_MI"
    from ase.build import bulk

    from msspec.cluster import hemispherical_cluster
    from msspec.config import TMatrixConfig
    from msspec.phagen import compute_potential_and_tmatrix

    clu_raw = hemispherical_cluster(
        bulk("MgO", "rocksalt", a=4.21, cubic=True),
        planes=3,
        radius=4.3,
        emitter_symbol="Mg",
        emitter_plane=2,
    )
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=1199.32,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=11),
    )
    bundle = compute_potential_and_tmatrix(clu_raw, cfg, lmaxt_override=11)
    return bundle.cluster, bundle.atom_types_1based, bundle.tmatrix, bundle.radial, "synthetic"


def run_e3() -> dict[str, object]:
    """Run P1 determinism, P2 MI-vs-SM convergence, C4 symmetry, Snell, DW, and EIG invariants."""
    clu, atypes, tmat, rad, cluster_source = _load_mgo()
    z_surf = float(np.max(clu.atoms.positions[:, 2]))
    th = np.linspace(-70.0, 70.0, 29)
    ph = np.zeros_like(th)

    cfg_mi = PEDConfig(
        level="2p",
        kinetic_energy_ev=1199.32,
        muffin_tin=MuffinTinConfig(interstitial_potential_ev=0.0),
        source=SourceConfig(
            photon_energy_ev=1253.6,
            theta_deg=-55.0,
            phi_deg=0.0,
            polarization=Polarization.UNPOLARIZED,
        ),
        detector=DetectorConfig(rotate_sample=True),
        vibrations=VibrationalConfig(mode="debye_waller"),
        solver=SolverConfig(algorithm=MSAlgorithm.MI, parity_mode=ParityMode.CODATA),
    )

    # P1: 0-ULP deterministic self-reproducibility
    r1 = run_ped(clu, atypes, tmat, rad, cfg_mi, th, ph, initl=2, ipotc=1, z_surf=z_surf)
    r2 = run_ped(clu, atypes, tmat, rad, cfg_mi, th, ph, initl=2, ipotc=1, z_surf=z_surf)
    p1_ok = _array_sha256(r1.direct_signal) == _array_sha256(r2.direct_signal) and _array_sha256(
        r1.cross_section
    ) == _array_sha256(r2.cross_section)
    positivity_ok = bool(np.all(r1.direct_signal > 0.0) and np.all(r1.cross_section >= 0.0))

    # P2: MI vs converged SM(35), SE(35), RE(G_1, omega=1), and RE(G_1, omega=0.8)
    cfg_sm = PEDConfig(
        level="2p",
        kinetic_energy_ev=1199.32,
        muffin_tin=MuffinTinConfig(interstitial_potential_ev=0.0),
        source=cfg_mi.source,
        detector=cfg_mi.detector,
        vibrations=cfg_mi.vibrations,
        solver=SolverConfig(
            algorithm=MSAlgorithm.SM, scattering_order=35, parity_mode=ParityMode.CODATA
        ),
    )
    r_sm = run_ped(clu, atypes, tmat, rad, cfg_sm, th, ph, initl=2, ipotc=1, z_surf=z_surf)
    mi_sm_max_rel = max_rel_err(r1.cross_section, r_sm.cross_section)
    mi_sm_l2 = l2_rel_err(r1.cross_section, r_sm.cross_section)
    p2_mi_sm_ok = mi_sm_max_rel <= 1e-12

    cfg_se = PEDConfig(
        level="2p",
        kinetic_energy_ev=1199.32,
        muffin_tin=cfg_mi.muffin_tin,
        source=cfg_mi.source,
        detector=cfg_mi.detector,
        vibrations=cfg_mi.vibrations,
        solver=SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=35),
    )
    r_se = run_ped(clu, atypes, tmat, rad, cfg_se, th, ph, initl=2, ipotc=1, z_surf=z_surf)
    mi_se_max_rel = max_rel_err(r1.cross_section, r_se.cross_section)
    p2_mi_se_ok = mi_se_max_rel <= 1e-12

    cfg_re1 = PEDConfig(
        level="2p",
        kinetic_energy_ev=1199.32,
        muffin_tin=cfg_mi.muffin_tin,
        source=cfg_mi.source,
        detector=cfg_mi.detector,
        vibrations=cfg_mi.vibrations,
        solver=SolverConfig(
            algorithm=MSAlgorithm.RE,
            scattering_order=35,
            renorm_mode=1,
            renorm_order=1,
            renorm_omega=1.0,
        ),
    )
    r_re1 = run_ped(clu, atypes, tmat, rad, cfg_re1, th, ph, initl=2, ipotc=1, z_surf=z_surf)
    re1_se_max_rel = max_rel_err(r_se.cross_section, r_re1.cross_section)
    p2_re1_se_ok = re1_se_max_rel <= 1e-14

    cfg_re08 = PEDConfig(
        level="2p",
        kinetic_energy_ev=1199.32,
        muffin_tin=cfg_mi.muffin_tin,
        source=cfg_mi.source,
        detector=cfg_mi.detector,
        vibrations=cfg_mi.vibrations,
        solver=SolverConfig(
            algorithm=MSAlgorithm.RE,
            scattering_order=35,
            renorm_mode=1,
            renorm_order=1,
            renorm_omega=0.8,
        ),
    )
    r_re08 = run_ped(clu, atypes, tmat, rad, cfg_re08, th, ph, initl=2, ipotc=1, z_surf=z_surf)
    re08_mi_max_rel = max_rel_err(r1.cross_section, r_re08.cross_section)
    p2_re08_mi_ok = re08_mi_max_rel <= 1e-10

    # EIG spectral radius
    eig_res = run_eig(clu, atypes, tmat, EIGConfig(max_iter=500, tol=1e-10))
    eig_ok = bool(eig_res.converged) and 0.0 < eig_res.spectral_radius < 1.0

    # Snell refraction shifts off-normal signal when VINT = 10 eV
    cfg_v10 = PEDConfig(
        level="2p",
        kinetic_energy_ev=1199.32,
        muffin_tin=MuffinTinConfig(interstitial_potential_ev=10.0),
        source=cfg_mi.source,
        detector=cfg_mi.detector,
        vibrations=cfg_mi.vibrations,
        solver=cfg_mi.solver,
    )
    r_v10 = run_ped(clu, atypes, tmat, rad, cfg_v10, th, ph, initl=2, ipotc=1, z_surf=z_surf)
    snell_shift = l2_rel_err(r1.cross_section, r_v10.cross_section)
    snell_ok = snell_shift > 1e-4

    # Debye-Waller damping reduces off-normal scattering vs u^2 = 0
    clu_dw = clu.copy()
    clu_dw.mean_square_vibration = np.full(len(clu_dw), 0.005, dtype=np.float64)
    r_dw = run_ped(clu_dw, atypes, tmat, rad, cfg_mi, th, ph, initl=2, ipotc=1, z_surf=z_surf)
    dw_diff = l2_rel_err(r1.cross_section, r_dw.cross_section)
    dw_ok = dw_diff > 1e-3

    # Exact C4 azimuthal symmetry on symmetric 5-atom Cu(001)-like cluster (normal-incidence light)
    atoms_c4 = Atoms(
        symbols=["Cu"] * 5,
        positions=[
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 1.8],
            [-2.0, 0.0, 1.8],
            [0.0, 2.0, 1.8],
            [0.0, -2.0, 1.8],
        ],
    )
    clu_c4 = Cluster(atoms=atoms_c4, absorber=0, mean_square_vibration=np.zeros(5))
    atypes_c4 = np.ones(5, dtype=np.int32)
    tmat_c4 = TMatrixData(
        k_wave=10.0 + 0.02j,
        lmax_type=np.array([4], dtype=np.int32),
        tl=np.array(
            [[0.3 - 0.1j], [0.2 - 0.2j], [0.1 - 0.15j], [0.05 - 0.05j], [0.01 - 0.01j]],
            dtype=np.complex128,
            order="F",
        ),
        n_types=1,
        lmax_global=4,
    )
    rad_c4 = RadialData(regular=np.array([0.02 + 0.001j, 0.05 - 0.002j, 0.0j, 0.0j, 0.0j]))
    cfg_c4 = PEDConfig(
        level="2p",
        kinetic_energy_ev=400.0,
        source=SourceConfig(
            photon_energy_ev=1253.6,
            theta_deg=0.0,
            phi_deg=0.0,
            polarization=Polarization.UNPOLARIZED,
        ),
        detector=DetectorConfig(rotate_sample=False),
        solver=SolverConfig(algorithm=MSAlgorithm.MI, parity_mode=ParityMode.CODATA),
    )
    th_c4 = np.array([35.0, 35.0, 35.0, 35.0])
    ph_c4 = np.array([0.0, 90.0, 180.0, 270.0])
    r_c4 = run_ped(
        clu_c4, atypes_c4, tmat_c4, rad_c4, cfg_c4, th_c4, ph_c4, initl=2, ipotc=1, z_surf=1.8
    )
    c4_err = float(
        np.max(np.abs(r_c4.cross_section - r_c4.cross_section[0])) / r_c4.cross_section[0]
    )
    c4_ok = c4_err <= 1e-12

    # Exact CE(ngr=5) == MI on 5-atom cluster
    cfg_ce5 = PEDConfig(
        level="2p",
        kinetic_energy_ev=400.0,
        source=cfg_c4.source,
        detector=cfg_c4.detector,
        solver=SolverConfig(algorithm=MSAlgorithm.CE, ce_group_size=5),
    )
    r_ce5 = run_ped(
        clu_c4, atypes_c4, tmat_c4, rad_c4, cfg_ce5, th_c4, ph_c4, initl=2, ipotc=1, z_surf=1.8
    )
    ce5_mi_err = max_rel_err(r_c4.cross_section, r_ce5.cross_section)
    p2_ce5_mi_ok = ce5_mi_err <= 1e-13

    checks = {
        "p1_determinism_0ulp": p1_ok,
        "positivity_and_finite": positivity_ok,
        "p2_mi_vs_sm35": p2_mi_sm_ok,
        "p2_mi_vs_se35": p2_mi_se_ok,
        "p2_re1_vs_se35": p2_re1_se_ok,
        "p2_re08_vs_mi": p2_re08_mi_ok,
        "p2_ce5_vs_mi": p2_ce5_mi_ok,
        "eig_spectral_radius": eig_ok,
        "snell_refraction_shift": snell_ok,
        "debye_waller_damping": dw_ok,
        "c4_azimuthal_symmetry": c4_ok,
    }
    return {
        "tier": "E3",
        "name": "physics_invariants",
        "passed": all(checks.values()),
        "cluster_source": cluster_source,
        "checks": checks,
        "metrics": {
            "mi_vs_sm35_max_rel": float(mi_sm_max_rel),
            "mi_vs_sm35_l2": float(mi_sm_l2),
            "mi_vs_se35_max_rel": float(mi_se_max_rel),
            "re1_vs_se35_max_rel": float(re1_se_max_rel),
            "re08_vs_mi_max_rel": float(re08_mi_max_rel),
            "ce5_vs_mi_max_rel": float(ce5_mi_err),
            "mgo_spectral_radius": float(eig_res.spectral_radius),
            "mgo_eig_iters": int(eig_res.n_iter),
            "mgo_eig_converged": bool(eig_res.converged),
            "snell_vint10_l2_shift": float(snell_shift),
            "debye_waller_l2_shift": float(dw_diff),
            "c4_max_rel_err": float(c4_err),
        },
    }
