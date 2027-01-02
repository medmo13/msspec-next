"""Tests for v0.0.33 features: preconditioned Block-GMRES, e_photon fix, baseline/Tz, AFM."""

from __future__ import annotations

import time

import numpy as np
from ase import Atoms
from ase.build import bulk

import msspec
from msspec._capi import find_library_path
from msspec.aed import AEDConfig, run_aed
from msspec.cluster import Cluster, hemispherical_cluster
from msspec.config import (
    ExchangeCorrelation,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    SolverConfig,
    TMatrixConfig,
)
from msspec.data import edge_binding_energy
from msspec.ped import run_ped
from msspec.phagen import compute_potential_and_tmatrix
from msspec.potential import (
    SitePotential,
    SpinResolvedPotential,
    build_scf_3d_potential,
    compute_dirac_tmatrix_from_potential,
)
from msspec.xas import XASConfig, run_xas_dirac_point, run_xas_point, run_xmcd, xmcd_sum_rules


def _bcc_fe_sphere(n_shells: int, a_bcc: float = 2.866) -> Cluster:
    shell_map: dict[float, list[list[float]]] = {}
    lim = 4
    for ix in range(-lim, lim + 1):
        for iy in range(-lim, lim + 1):
            for iz in range(-lim, lim + 1):
                for fx, fy, fz in ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)):
                    p = np.array([ix + fx, iy + fy, iz + fz], dtype=np.float64) * a_bcc
                    rk = round(float(np.linalg.norm(p)), 6)
                    shell_map.setdefault(rk, []).append(p.tolist())
    pts: list[list[float]] = []
    for rk in sorted(shell_map)[:n_shells]:
        pts.extend(sorted(shell_map[rk]))
    return Cluster(atoms=Atoms(symbols=["Fe"] * len(pts), positions=pts), absorber=0)


def test_preconditioned_block_gmres_fe_n51_white_line() -> None:
    """Right shell-block Jacobi Block-GMRES converges on unitary Fe 3d resonance at N=51."""
    clu = _bcc_fe_sphere(5)
    assert len(clu) == 51
    pot, _ = build_scf_3d_potential(
        "Fe", 26, target_moment_mu_b=2.2, target_d_holes=3.39, r_mt_bohr=2.35, nr=400
    )
    energies = np.array([1.5, 4.0, 8.0])
    mt = MuffinTinConfig(relativistic_mode="dirac")
    tm = TMatrixConfig(imaginary_part_ev=0.4, lmax_mode="imposed", lmaxt=3)
    cfg_mi = XASConfig(
        level="2p3/2", muffin_tin=mt, tmatrix=tm, solver=SolverConfig(algorithm=MSAlgorithm.MI)
    )
    cfg_gm = XASConfig(
        level="2p3/2",
        muffin_tin=mt,
        tmatrix=tm,
        solver=SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=30, gmres_tol=1e-10),
    )
    l3_mi = run_xmcd(
        clu, cfg_mi, energies, lmaxt_override=3, potential=pot, energy_reference="fermi"
    )
    t0 = time.perf_counter()
    l3_gm = run_xmcd(
        clu, cfg_gm, energies, lmaxt_override=3, potential=pot, energy_reference="fermi"
    )
    dt_gm = time.perf_counter() - t0
    rel_err = float(
        max(
            np.max(np.abs(l3_gm.sigma_plus - l3_mi.sigma_plus)) / np.max(np.abs(l3_mi.sigma_plus)),
            np.max(np.abs(l3_gm.sigma_minus - l3_mi.sigma_minus))
            / np.max(np.abs(l3_mi.sigma_minus)),
        )
    )
    assert rel_err < 1e-10, f"Preconditioned Block-GMRES error vs MI: {rel_err:.3e}"
    lib_str = str(find_library_path())
    if "build_debug" not in lib_str and "build_asan" not in lib_str:
        assert dt_gm < 25.0, f"Expected N=51 Fe L3 GMRES (6 solves) < 25 s, got {dt_gm:.2f} s"


def test_default_photon_energy_and_sum_rule_modes() -> None:
    """Default e_photon = E_edge + E_k eliminates 18x tail ramp; r > 0 in all modes; Tz works."""
    assert abs(edge_binding_energy("Fe", "2p3/2") - 706.8) < 1e-6
    clu = _bcc_fe_sphere(2)
    pot, _ = build_scf_3d_potential(
        "Fe", 26, target_moment_mu_b=2.2, target_d_holes=3.39, r_mt_bohr=2.35, nr=400
    )
    energies = np.linspace(0.5, 16.0, 20)
    mt = MuffinTinConfig(relativistic_mode="dirac")
    sol = SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=30, gmres_tol=1e-10)
    l3 = run_xmcd(
        clu,
        XASConfig(
            level="2p3/2",
            muffin_tin=mt,
            tmatrix=TMatrixConfig(imaginary_part_ev=0.4, lmax_mode="imposed", lmaxt=3),
            solver=sol,
        ),
        energies,
        lmaxt_override=3,
        potential=pot,
        energy_reference="fermi",
    )
    l2 = run_xmcd(
        clu,
        XASConfig(
            level="2p1/2",
            muffin_tin=mt,
            tmatrix=TMatrixConfig(imaginary_part_ev=0.6, lmax_mode="imposed", lmaxt=3),
            solver=sol,
        ),
        energies,
        lmaxt_override=3,
        potential=pot,
        energy_reference="fermi",
    )
    # Verify default photon_energy_ev=None matches explicit E_edge + E_k to machine precision
    e_edge_fe_l3 = edge_binding_energy("Fe", "2p3/2")
    e_chk = float(energies[-1])
    ped_chk = PEDConfig(level="2p3/2", kinetic_energy_ev=e_chk, muffin_tin=mt)
    co, go, dm = compute_dirac_tmatrix_from_potential(
        clu, pot, ped_chk, float(pot.e_fermi_ry) + e_chk / 13.605693122994, lmaxt_override=3
    )
    pol_iso = "isotropic"
    s_def = run_xas_dirac_point(
        co,
        go,
        dm,
        XASConfig(
            level="2p3/2",
            polarization=pol_iso,
            muffin_tin=mt,
            tmatrix=TMatrixConfig(imaginary_part_ev=0.4, lmax_mode="imposed", lmaxt=3),
            solver=sol,
            photon_energy_ev=None,
        ),
        e_chk,
    )
    s_exp = run_xas_dirac_point(
        co,
        go,
        dm,
        XASConfig(
            level="2p3/2",
            polarization=pol_iso,
            muffin_tin=mt,
            tmatrix=TMatrixConfig(imaginary_part_ev=0.4, lmax_mode="imposed", lmaxt=3),
            solver=sol,
            photon_energy_ev=e_edge_fe_l3 + e_chk,
        ),
        e_chk,
    )
    np.testing.assert_allclose(s_def, s_exp, rtol=1e-14, atol=1e-14)
    # White-line peak-to-tail decay confirms the 18x artificial e_photon ramp is gone
    assert float(l3.xas_avg[-1]) < 0.25 * float(np.max(l3.xas_avg))

    # All sum-rule baseline modes yield positive r
    for mode in ("combined", "separate_edges", "none"):
        sr = xmcd_sum_rules(l3, l2, n_holes=3.39, step_edge_mode=mode)
        assert sr.r > 0.0, f"Expected r > 0 for mode={mode!r}, got {sr.r}"

    # Non-magnetic baseline & <T_z> subtraction
    nm_sites = {
        k: SitePotential.from_v_avg_b_xc(
            s.symbol, s.z_nuc, s.r_mesh_bohr, s.v_avg_ry, np.zeros_like(s.b_xc_ry), s.r_mt_bohr
        )
        for k, s in pot.sites.items()
    }
    pot_nm = SpinResolvedPotential(sites=nm_sites, v_con_ry=pot.v_con_ry, e_fermi_ry=pot.e_fermi_ry)
    b3 = run_xmcd(
        clu,
        XASConfig(
            level="2p3/2",
            muffin_tin=mt,
            tmatrix=TMatrixConfig(imaginary_part_ev=0.4, lmax_mode="imposed", lmaxt=3),
            solver=sol,
        ),
        energies,
        lmaxt_override=3,
        potential=pot_nm,
        energy_reference="fermi",
    )
    b2 = run_xmcd(
        clu,
        XASConfig(
            level="2p1/2",
            muffin_tin=mt,
            tmatrix=TMatrixConfig(imaginary_part_ev=0.6, lmax_mode="imposed", lmaxt=3),
            solver=sol,
        ),
        energies,
        lmaxt_override=3,
        potential=pot_nm,
        energy_reference="fermi",
    )
    # Test array baseline with half-step offset and Tz correction
    sr_tz = xmcd_sum_rules(
        l3,
        l2,
        n_holes=3.39,
        step_edge_mode="baseline",
        continuum_baseline=(0.5 * b3.xas_avg, 0.5 * b2.xas_avg),
        t_z_mu_b=0.1,
    )
    assert sr_tz.r > 0.0
    assert np.isclose(sr_tz.m_spin_mu_b, sr_tz.m_spin_eff_mu_b - 0.7, rtol=1e-12)


def test_afm_per_label_site_potential_cancels_xmcd() -> None:
    """Inversion-symmetric AFM dimer (Fe_up at 0 deg, Fe_dn at 180 deg) yields zero net XMCD."""
    pot_fe, _ = build_scf_3d_potential(
        "Fe", 26, target_moment_mu_b=2.2, target_d_holes=3.39, r_mt_bohr=2.35, nr=200
    )
    fe_site = pot_fe.sites["Fe"]
    # Build identical potential labeled Fe_up and Fe_dn; oppose moments via mag_direction_deg
    pot_afm = SpinResolvedPotential(
        sites={"Fe_up": fe_site, "Fe_dn": fe_site},
        v_con_ry=pot_fe.v_con_ry,
        e_fermi_ry=pot_fe.e_fermi_ry,
    )
    atoms = Atoms(symbols=["Fe", "Fe"], positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]])
    clu_a = Cluster(atoms=atoms, absorber=0, site_labels=("Fe_up", "Fe_dn"))
    clu_b = Cluster(atoms=atoms, absorber=1, site_labels=("Fe_up", "Fe_dn"))
    mt = MuffinTinConfig(
        relativistic_mode="dirac",
        mag_direction_deg={"Fe_up": (0.0, 0.0), "Fe_dn": (180.0, 0.0)},
    )
    tm = TMatrixConfig(imaginary_part_ev=0.5, lmax_mode="imposed", lmaxt=2)
    sol = SolverConfig(algorithm=MSAlgorithm.MI)
    energies = np.array([2.0, 6.0])
    # Evaluate both sublattices using fixed lab-frame circular polarization along +z
    e_p = (1.0 / np.sqrt(2.0), 1.0j / np.sqrt(2.0), 0.0)
    e_m = (1.0 / np.sqrt(2.0), -1.0j / np.sqrt(2.0), 0.0)
    xmcd_sum = np.zeros_like(energies)
    xas_sum = np.zeros_like(energies)
    for idx, ke in enumerate(energies):
        ped_cfg = PEDConfig(
            level="2p3/2", kinetic_energy_ev=float(ke), muffin_tin=mt, tmatrix=tm, solver=sol
        )
        e_ry = float(pot_afm.e_fermi_ry) + float(ke) / 13.605693122994
        for clu in (clu_a, clu_b):
            c_out, grp, dmat = compute_dirac_tmatrix_from_potential(
                clu, pot_afm, ped_cfg, e_ry, lmaxt_override=2
            )
            sp, _ = run_xas_dirac_point(
                c_out,
                grp,
                dmat,
                XASConfig(level="2p3/2", polarization=e_p, muffin_tin=mt, tmatrix=tm, solver=sol),
                float(ke),
            )
            sm, _ = run_xas_dirac_point(
                c_out,
                grp,
                dmat,
                XASConfig(level="2p3/2", polarization=e_m, muffin_tin=mt, tmatrix=tm, solver=sol),
                float(ke),
            )
            xmcd_sum[idx] += sp - sm
            xas_sum[idx] += 0.5 * (sp + sm)
    asym = float(np.max(np.abs(xmcd_sum) / np.maximum(xas_sum, 1e-30)))
    assert asym < 1e-13, f"AFM sublattice XMCD cancellation failed: {asym:.3e}"


def test_scalar_gmres_matches_mi_ped_xas_aed() -> None:
    """Scalar Block-GMRES matches MI to < 1e-10 across PED, XAS, and AED."""
    cu = bulk("Cu", "fcc", a=3.615, cubic=True)
    clu = hemispherical_cluster(cu, planes=3, radius=4.5, emitter_plane=1)
    cfg_mi = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=200.0,
        tmatrix=TMatrixConfig(
            exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_REAL,
            lmax_mode="imposed",
            lmaxt=3,
        ),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_gm = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=200.0,
        tmatrix=TMatrixConfig(
            exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_REAL,
            lmax_mode="imposed",
            lmaxt=3,
        ),
        solver=SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=30, gmres_tol=1e-11),
    )
    bundle = compute_potential_and_tmatrix(clu, cfg_mi, lmaxt_override=3)
    th = np.array([0.0, 25.0, 45.0])
    ph = np.zeros(3)

    p_mi = run_ped(
        bundle.cluster, bundle.atom_types_1based, bundle.tmatrix, bundle.radial, cfg_mi, th, ph
    )
    p_gm = run_ped(
        bundle.cluster, bundle.atom_types_1based, bundle.tmatrix, bundle.radial, cfg_gm, th, ph
    )
    assert (
        np.max(np.abs(p_gm.cross_section - p_mi.cross_section)) / np.max(p_mi.cross_section) < 1e-10
    )

    x_mi, _ = run_xas_point(
        bundle.cluster,
        bundle.atom_types_1based,
        bundle.tmatrix,
        bundle.radial,
        XASConfig(level="2p3/2", tmatrix=cfg_mi.tmatrix, solver=cfg_mi.solver),
        200.0,
    )
    x_gm, _ = run_xas_point(
        bundle.cluster,
        bundle.atom_types_1based,
        bundle.tmatrix,
        bundle.radial,
        XASConfig(level="2p3/2", tmatrix=cfg_gm.tmatrix, solver=cfg_gm.solver),
        200.0,
    )
    assert abs(x_gm - x_mi) / max(abs(x_mi), 1e-30) < 1e-10

    a_mi = run_aed(
        bundle.cluster,
        bundle.atom_types_1based,
        bundle.tmatrix,
        AEDConfig(kinetic_energy_ev=200.0, l_emit=1, tmatrix=cfg_mi.tmatrix, solver=cfg_mi.solver),
        th,
        ph,
    )
    a_gm = run_aed(
        bundle.cluster,
        bundle.atom_types_1based,
        bundle.tmatrix,
        AEDConfig(kinetic_energy_ev=200.0, l_emit=1, tmatrix=cfg_gm.tmatrix, solver=cfg_gm.solver),
        th,
        ph,
    )
    assert (
        np.max(np.abs(a_gm.cross_section - a_mi.cross_section)) / np.max(a_mi.cross_section) < 1e-10
    )


def test_public_all_unchanged_v0033() -> None:
    """Keep msspec.__all__ a superset of v0.0.32 (PotentialCache added in v0.0.34)."""
    expected_v0032 = {
        "__version__",
        "AEDConfig",
        "Cluster",
        "DetectorConfig",
        "EIGConfig",
        "EIGResult",
        "EmptySphere",
        "EnergyScanResult",
        "ExchangeCorrelation",
        "LEEDConfig",
        "LEEDResult",
        "MSAlgorithm",
        "MeanFreePathModel",
        "MuffinTinConfig",
        "PEDConfig",
        "PEDResult",
        "ParityMode",
        "Polarization",
        "ScfPotentialResult",
        "SitePotential",
        "SolverConfig",
        "SourceConfig",
        "SpinResolvedPotential",
        "Sweep",
        "TMatrixConfig",
        "VibrationalConfig",
        "XASConfig",
        "XASResult",
        "XMCDResult",
        "XMCDSumRuleResult",
        "add_empty_spheres",
        "aed",
        "average_tmatrix_debye_waller",
        "build_scf_3d_potential",
        "compute_dirac_tmatrix_from_potential",
        "cluster",
        "config",
        "data",
        "debye_mean_square_displacement",
        "eig",
        "hemispherical_cluster",
        "leed",
        "math",
        "pearson_r",
        "ped",
        "phagen",
        "phagen_bridge",
        "potential",
        "r1",
        "r2",
        "r_pendry",
        "results",
        "rfactor",
        "run_aed",
        "run_aed_from_atoms",
        "run_eig",
        "run_leed",
        "run_ped",
        "run_ped_dirac",
        "run_ped_dirac_from_atoms",
        "run_ped_from_atoms",
        "run_ped_multi_emitter",
        "run_sweep",
        "run_xas",
        "run_xas_dirac_point",
        "run_xas_point",
        "run_xmcd",
        "scan_aed_stereogram",
        "scan_aed_theta",
        "scan_energy",
        "scan_leed_iv",
        "scan_phi",
        "scan_stereogram",
        "scan_theta",
        "sweep",
        "xas",
        "xmcd_sum_rules",
    }
    assert expected_v0032.issubset(set(msspec.__all__))
    assert set(msspec.__all__) - expected_v0032 == {
        "PotentialCache",
        "apply_radial_hl_overlay",
        "apply_z_plus_1_core_hole",
        "import_qe_ppx",
        "import_sprkkr_pot",
        "import_vasp_locpot_chgcar",
        "importers",
        "set_num_threads",
        "FitResult",
        "build_slab_emitters",
        "fit",
        "fit_structure",
        "run_ped_dirac_exchange_split",
        "AAAResult",
        "AdjointPEDResult",
        "aaa",
        "aaa_approximate",
        "adjoint",
        "adjoint_ped_loss_and_grad",
        "run_xas_aaa",
        "run_xmcd_aaa",
        "scan_energy_aaa",
    }
