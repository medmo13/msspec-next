"""E8: Non-magnetic full Dirac (spin-orbit) relativistic physics & symmetry gates."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from msspec.cluster import Cluster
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
from msspec.ped import run_ped, run_ped_dirac, run_ped_from_atoms
from msspec.phagen import (
    build_cg_matrix,
    compute_dirac_potential_and_tmatrix,
    compute_potential_and_tmatrix,
    solve_dirac_magnetic_tmatrix,
    solve_dirac_phase_shifts,
)
from msspec.phagen_bridge import DiracTMatrixData
from msspec.xas import (
    XASConfig,
    run_xas,
    run_xas_dirac_point,
    run_xas_point,
    run_xmcd,
    xmcd_sum_rules,
)


def make_degenerate_dirac_tmatrix(
    tl_scalar: np.ndarray,
    lmax_type: np.ndarray,
    k_wave: complex,
    rad_minus: complex = 0.0j,
    rad_plus: complex = 1.0 + 0.0j,
    irreg_minus: complex = 0.0j,
    irreg_plus: complex = 0.0j,
) -> DiracTMatrixData:
    """Broadcast a scalar T-matrix ``tl(l, t)`` identically to both ``j = l ± 1/2`` channels."""
    lmax_g = int(tl_scalar.shape[0] - 1)
    n_types = int(tl_scalar.shape[1])
    tl_kap = np.zeros((2 * lmax_g + 1, n_types), dtype=np.complex128, order="F")
    tl_kap[0, :] = tl_scalar[0, :]
    for ell in range(1, lmax_g + 1):
        tl_kap[2 * ell - 1, :] = tl_scalar[ell, :]
        tl_kap[2 * ell, :] = tl_scalar[ell, :]
    return DiracTMatrixData(
        k_wave=k_wave,
        lmax_type=np.asarray(lmax_type, dtype=np.int32),
        tl_kappa=tl_kap,
        n_types=n_types,
        lmax_global=lmax_g,
        rad_minus=rad_minus,
        rad_plus=rad_plus,
        irreg_minus=irreg_minus,
        irreg_plus=irreg_plus,
    )


def _make_au_c4_cluster(a_ang: float = 2.88) -> Cluster:
    """Compact 5-atom C4-symmetric Au cluster (emitter at origin)."""
    atoms = Atoms(
        symbols=["Au", "Au", "Au", "Au", "Au"],
        positions=[
            [0.0, 0.0, 0.0],
            [a_ang, 0.0, 0.0],
            [-a_ang, 0.0, 0.0],
            [0.0, a_ang, 0.0],
            [0.0, -a_ang, 0.0],
        ],
    )
    return Cluster(atoms=atoms, absorber=0)


def run_e8() -> dict[str, object]:
    """Run all five Tier E8 relativistic Dirac & spin-orbit verification gates."""
    # 1. Clebsch-Gordan orthogonality / unitarity (lmax = 0..8)
    cg_max_err = 0.0
    for lmax in (0, 1, 2, 3, 5, 8):
        cmat = build_cg_matrix(lmax)
        eye = np.eye(cmat.shape[0])
        cg_max_err = max(
            cg_max_err,
            float(np.max(np.abs(cmat @ cmat.T - eye))),
            float(np.max(np.abs(cmat.T @ cmat - eye))),
        )
    cg_ok = cg_max_err < 1e-14

    # 2. Relativistic optical theorem per kappa on real spherical well
    nr = 600
    r_mesh = np.linspace(2.2 / nr, 2.2, nr)
    v_well = np.full(nr, -3.5, dtype=np.float64)
    _, tl_d = solve_dirac_phase_shifts(r_mesh, v_well, 4.0, 5, nr_limit=False)
    opt_max_err = float(np.max(np.abs(np.imag(-tl_d) - np.abs(tl_d) ** 2)))
    opt_ok = opt_max_err < 1e-11

    # 3. Exact c -> inf reduction of Dirac PED & XAS to scalar + subshell additivity
    clu = _make_au_c4_cluster()
    cfg_nr = PEDConfig(
        level="2p",
        kinetic_energy_ev=300.0,
        source=SourceConfig(photon_energy_ev=1253.6, polarization=Polarization.UNPOLARIZED),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    bundle = compute_potential_and_tmatrix(clu, cfg_nr, lmaxt_override=3)
    dmat_deg = make_degenerate_dirac_tmatrix(
        bundle.tmatrix.tl,
        bundle.tmatrix.lmax_type,
        bundle.tmatrix.k_wave,
        rad_minus=complex(bundle.radial.regular[0]),
        rad_plus=complex(bundle.radial.regular[1]),
        irreg_minus=bundle.radial.irreg_minus,
        irreg_plus=bundle.radial.irreg_plus,
    )
    th = np.array([0.0, 20.0, 40.0, 60.0], dtype=np.float64)
    ph = np.array([0.0, 15.0, 30.0, 45.0], dtype=np.float64)

    ped_sc = run_ped(
        bundle.cluster, bundle.atom_types_1based, bundle.tmatrix, bundle.radial, cfg_nr, th, ph
    )
    ped_dir_full = run_ped_dirac(
        bundle.cluster, bundle.atom_types_1based, dmat_deg, cfg_nr, th, ph, kappa_i_sel=0
    )
    ped_dir_p12 = run_ped_dirac(
        bundle.cluster, bundle.atom_types_1based, dmat_deg, cfg_nr, th, ph, kappa_i_sel=1
    )
    ped_dir_p32 = run_ped_dirac(
        bundle.cluster, bundle.atom_types_1based, dmat_deg, cfg_nr, th, ph, kappa_i_sel=-2
    )

    ped_dir_rel_err = max(
        float(
            np.max(np.abs(ped_dir_full.direct_signal - ped_sc.direct_signal))
            / np.max(np.abs(ped_sc.direct_signal))
        ),
        float(
            np.max(np.abs(ped_dir_full.cross_section - ped_sc.cross_section))
            / np.max(np.abs(ped_sc.cross_section))
        ),
    )
    ped_add_err = max(
        float(
            np.max(
                np.abs(
                    (ped_dir_p12.direct_signal + ped_dir_p32.direct_signal)
                    - ped_dir_full.direct_signal
                )
            )
            / np.max(np.abs(ped_dir_full.direct_signal))
        ),
        float(
            np.max(
                np.abs(
                    (ped_dir_p12.cross_section + ped_dir_p32.cross_section)
                    - ped_dir_full.cross_section
                )
            )
            / np.max(np.abs(ped_dir_full.cross_section))
        ),
    )

    xas_cfg = XASConfig(
        level="2p", polarization="isotropic", tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3)
    )
    sx_sc, s0_sc = run_xas_point(
        bundle.cluster, bundle.atom_types_1based, bundle.tmatrix, bundle.radial, xas_cfg, 300.0
    )
    sx_full, s0_full = run_xas_dirac_point(
        bundle.cluster, bundle.atom_types_1based, dmat_deg, xas_cfg, 300.0, kappa_i_sel=0
    )
    sx_p12, s0_p12 = run_xas_dirac_point(
        bundle.cluster, bundle.atom_types_1based, dmat_deg, xas_cfg, 300.0, kappa_i_sel=1
    )
    sx_p32, s0_p32 = run_xas_dirac_point(
        bundle.cluster, bundle.atom_types_1based, dmat_deg, xas_cfg, 300.0, kappa_i_sel=-2
    )

    xas_rel_err = max(abs(sx_full - sx_sc) / abs(sx_sc), abs(s0_full - s0_sc) / abs(s0_sc))
    xas_add_err = max(
        abs((sx_p12 + sx_p32) - sx_full) / abs(sx_full),
        abs((s0_p12 + s0_p32) - s0_full) / abs(s0_full),
    )
    nr_limit_ok = (
        ped_dir_rel_err < 1e-12
        and ped_add_err < 1e-12
        and xas_rel_err < 1e-12
        and xas_add_err < 1e-12
    )

    # 4. Heavy-atom Au 2p3/2 Fano spin polarization, helicity reversal, and unpolarized C4 symmetry
    cfg_l = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=300.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(
            photon_energy_ev=1253.6,
            theta_deg=0.0,
            phi_deg=0.0,
            polarization=Polarization.CIRCULAR_LEFT,
        ),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_r = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=300.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(
            photon_energy_ev=1253.6,
            theta_deg=0.0,
            phi_deg=0.0,
            polarization=Polarization.CIRCULAR_RIGHT,
        ),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    clu_d, grp_d, dmat_au = compute_dirac_potential_and_tmatrix(
        clu, cfg_l, lmaxt_override=3, nr_limit=False
    )
    th_f = np.array([0.0, 25.0, 45.0], dtype=np.float64)
    ph_f = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    res_l = run_ped_dirac(clu_d, grp_d, dmat_au, cfg_l, th_f, ph_f)
    res_r = run_ped_dirac(clu_d, grp_d, dmat_au, cfg_r, th_f, ph_f)

    assert (
        res_l.spin_up is not None
        and res_l.spin_down is not None
        and res_l.spin_polarization is not None
    )
    assert (
        res_r.spin_up is not None
        and res_r.spin_down is not None
        and res_r.spin_polarization is not None
    )
    pz_l = res_l.spin_polarization[2]
    pz_r = res_r.spin_polarization[2]
    fano_max_pz = float(np.max(np.abs(pz_l)))
    helicity_err = float(np.max(np.abs(pz_l + pz_r)))
    spin_sum_err = float(
        np.max(np.abs((res_l.spin_up + res_l.spin_down) - res_l.cross_section))
        / np.max(np.abs(res_l.cross_section))
    )
    pol_norm_max = float(np.max(np.linalg.norm(res_l.spin_polarization, axis=0)))

    cfg_unp = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=300.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(
            photon_energy_ev=1253.6,
            theta_deg=0.0,
            phi_deg=0.0,
            polarization=Polarization.UNPOLARIZED,
        ),
        detector=DetectorConfig(rotate_sample=False),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    th_c4 = np.array([35.0, 35.0, 35.0, 35.0], dtype=np.float64)
    ph_c4 = np.array([17.0, 107.0, 197.0, 287.0], dtype=np.float64)
    res_c4 = run_ped_dirac(clu_d, grp_d, dmat_au, cfg_unp, th_c4, ph_c4)
    c4_err = float(
        np.max(np.abs(res_c4.cross_section - res_c4.cross_section[0]))
        / np.max(np.abs(res_c4.cross_section))
    )
    fano_and_sym_ok = (
        fano_max_pz > 1e-3
        and helicity_err < 1e-12
        and spin_sum_err < 1e-13
        and pol_norm_max <= 1.0 + 1e-12
        and c4_err < 1e-11
    )

    # 5. End-to-end auto-dispatch via run_ped_from_atoms and run_xas
    ped_auto = run_ped_from_atoms(
        clu, cfg_unp, np.array([0.0, 30.0]), np.array([0.0, 0.0]), lmaxt_override=3
    )
    xas_auto_cfg = XASConfig(
        level="2p3/2",
        polarization="isotropic",
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
    )
    xas_auto = run_xas(clu, xas_auto_cfg, np.array([300.0]), lmaxt_override=3)
    dispatch_ok = (
        ped_auto.algorithm == "Dirac-MI"
        and ped_auto.spin_polarization is not None
        and xas_auto.algorithm == "Dirac-MI"
        and bool(np.all(np.isfinite(xas_auto.sigma)))
        and float(xas_auto.sigma[0]) > 0.0
    )

    # 6. Iterative Dirac solvers (GMRES, SE, RE) match dense MI
    cfg_gm = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=300.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(
            photon_energy_ev=1253.6,
            theta_deg=0.0,
            phi_deg=0.0,
            polarization=Polarization.CIRCULAR_LEFT,
        ),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
        solver=SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=20, gmres_tol=1e-12),
    )
    res_gm = run_ped_dirac(clu_d, grp_d, dmat_au, cfg_gm, th_f, ph_f)
    assert (
        res_gm.spin_up is not None
        and res_gm.spin_down is not None
        and res_gm.spin_polarization is not None
    )
    gmres_dir_err = float(
        np.max(np.abs(res_gm.direct_signal - res_l.direct_signal))
        / np.max(np.abs(res_l.direct_signal))
    )
    gmres_rel_err = float(
        np.max(np.abs(res_gm.cross_section - res_l.cross_section))
        / np.max(np.abs(res_l.cross_section))
    )
    gmres_sup_err = float(
        np.max(np.abs(res_gm.spin_up - res_l.spin_up)) / np.max(np.abs(res_l.spin_up))
    )
    gmres_sdn_err = float(
        np.max(np.abs(res_gm.spin_down - res_l.spin_down)) / np.max(np.abs(res_l.spin_down))
    )
    gmres_pol_err = float(np.max(np.abs(res_gm.spin_polarization - res_l.spin_polarization)))

    cfg_se = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=300.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(
            photon_energy_ev=1253.6,
            theta_deg=0.0,
            phi_deg=0.0,
            polarization=Polarization.CIRCULAR_LEFT,
        ),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
        solver=SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=25),
    )
    res_se = run_ped_dirac(clu_d, grp_d, dmat_au, cfg_se, th_f, ph_f)
    assert (
        res_se.spin_up is not None
        and res_se.spin_down is not None
        and res_se.spin_polarization is not None
    )
    se_dir_err = float(
        np.max(np.abs(res_se.direct_signal - res_l.direct_signal))
        / np.max(np.abs(res_l.direct_signal))
    )
    se_rel_err = float(
        np.max(np.abs(res_se.cross_section - res_l.cross_section))
        / np.max(np.abs(res_l.cross_section))
    )
    se_sup_err = float(
        np.max(np.abs(res_se.spin_up - res_l.spin_up)) / np.max(np.abs(res_l.spin_up))
    )
    se_sdn_err = float(
        np.max(np.abs(res_se.spin_down - res_l.spin_down)) / np.max(np.abs(res_l.spin_down))
    )
    se_pol_err = float(np.max(np.abs(res_se.spin_polarization - res_l.spin_polarization)))

    iter_ok = (
        max(gmres_dir_err, gmres_rel_err, gmres_sup_err, gmres_sdn_err, gmres_pol_err) < 1e-10
        and max(se_dir_err, se_rel_err, se_sup_err, se_sdn_err, se_pol_err) < 1e-10
    )

    # 7. Magnetic Dirac (B_xc): generalized optical theorem, XMCD flip, L3/L2 sign, rotation
    b_well = np.full(nr, 0.45, dtype=np.float64)
    t_mag = solve_dirac_magnetic_tmatrix(
        r_mesh, v_well, b_well, 3.0, 3, z_nuc=0, theta_m_deg=53.0, phi_m_deg=37.0
    )
    anti_herm = (t_mag - t_mag.conj().T) / 2.0j
    mag_opt_err = float(np.max(np.abs(-anti_herm - t_mag.conj().T @ t_mag)))

    h_fe = 0.5 * 2.866
    fe_pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [h_fe, h_fe, h_fe],
            [h_fe, h_fe, -h_fe],
            [h_fe, -h_fe, h_fe],
            [h_fe, -h_fe, -h_fe],
            [-h_fe, h_fe, h_fe],
            [-h_fe, h_fe, -h_fe],
            [-h_fe, -h_fe, h_fe],
            [-h_fe, -h_fe, -h_fe],
        ]
    )
    clu_fe = Cluster(atoms=Atoms(symbols=["Fe"] * 9, positions=fe_pos), absorber=0)
    tm_fe = TMatrixConfig(lmax_mode="imposed", lmaxt=3)
    xmcd_p = run_xmcd(
        clu_fe,
        XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac", b_xc_ev={"Fe": 2.0}),
            tmatrix=tm_fe,
        ),
        np.array([60.0]),
        lmaxt_override=3,
    )
    xmcd_m = run_xmcd(
        clu_fe,
        XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac", b_xc_ev={"Fe": -2.0}),
            tmatrix=tm_fe,
        ),
        np.array([60.0]),
        lmaxt_override=3,
    )
    xmcd_l2 = run_xmcd(
        clu_fe,
        XASConfig(
            level="2p1/2",
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac", b_xc_ev={"Fe": 2.0}),
            tmatrix=tm_fe,
        ),
        np.array([60.0]),
        lmaxt_override=3,
    )
    xmcd_flip_err = float(
        np.abs(xmcd_p.xmcd[0] + xmcd_m.xmcd[0]) / max(float(np.abs(xmcd_p.xas_avg[0])), 1e-30)
    )
    l3_l2_opp = bool(np.sign(xmcd_p.xmcd[0]) == -np.sign(xmcd_l2.xmcd[0]))

    th_r, ph_r = np.deg2rad(42.0), np.deg2rad(29.0)
    ct, st, cp, sp = np.cos(th_r), np.sin(th_r), np.cos(ph_r), np.sin(ph_r)
    rot_m = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]]) @ np.array(
        [[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]]
    )
    clu_fe_r = Cluster(atoms=Atoms(symbols=["Fe"] * 9, positions=fe_pos @ rot_m.T), absorber=0)
    xmcd_r = run_xmcd(
        clu_fe_r,
        XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(
                relativistic_mode="dirac",
                b_xc_ev={"Fe": 2.0},
                mag_direction_deg=(42.0, 29.0),
            ),
            tmatrix=tm_fe,
        ),
        np.array([60.0]),
        lmaxt_override=3,
    )
    mag_rot_err = float(
        np.abs(xmcd_r.xmcd[0] - xmcd_p.xmcd[0]) / max(float(np.abs(xmcd_p.xmcd[0])), 1e-30)
    )
    mag_ok = mag_opt_err < 1e-11 and xmcd_flip_err < 1e-12 and l3_l2_opp and mag_rot_err < 1e-10

    # 8. Radial LSDA B_xc(r) Fe XMCD + sum-rule check
    en_sr = np.array([50.0, 70.0, 90.0])
    lsda_l3_p = run_xmcd(
        clu_fe,
        XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(
                relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": 2.2}
            ),
            tmatrix=tm_fe,
        ),
        en_sr,
        lmaxt_override=3,
    )
    lsda_l3_m = run_xmcd(
        clu_fe,
        XASConfig(
            level="2p3/2",
            muffin_tin=MuffinTinConfig(
                relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": -2.2}
            ),
            tmatrix=tm_fe,
        ),
        en_sr,
        lmaxt_override=3,
    )
    lsda_l2_p = run_xmcd(
        clu_fe,
        XASConfig(
            level="2p1/2",
            muffin_tin=MuffinTinConfig(
                relativistic_mode="dirac", magnetic_moments_mu_b={"Fe": 2.2}
            ),
            tmatrix=tm_fe,
        ),
        en_sr,
        lmaxt_override=3,
    )
    lsda_flip_err = float(
        np.max(np.abs(lsda_l3_p.xmcd + lsda_l3_m.xmcd)) / np.max(np.abs(lsda_l3_p.xas_avg))
    )
    lsda_sr = xmcd_sum_rules(lsda_l3_p, lsda_l2_p, n_holes=3.39, step_edge_subtract=False)
    lsda_ok = bool(
        lsda_flip_err < 1e-12
        and bool(np.all(np.sign(lsda_l3_p.xmcd) == -np.sign(lsda_l2_p.xmcd)))
        and np.isfinite(lsda_sr.m_orb_mu_b)
        and np.isfinite(lsda_sr.m_spin_eff_mu_b)
    )

    passed = (
        cg_ok
        and opt_ok
        and nr_limit_ok
        and fano_and_sym_ok
        and dispatch_ok
        and iter_ok
        and mag_ok
        and lsda_ok
    )
    return {
        "tier": "E8",
        "name": "dirac_spin_orbit",
        "passed": passed,
        "cg_max_err": cg_max_err,
        "optical_theorem_max_err": opt_max_err,
        "ped_nr_limit_rel_err": ped_dir_rel_err,
        "ped_subshell_add_err": ped_add_err,
        "xas_nr_limit_rel_err": xas_rel_err,
        "xas_subshell_add_err": xas_add_err,
        "au_fano_max_pz": fano_max_pz,
        "au_helicity_reversal_err": helicity_err,
        "spin_sum_rel_err": spin_sum_err,
        "spin_pol_norm_max": pol_norm_max,
        "c4_symmetry_rel_err": c4_err,
        "auto_dispatch_ok": dispatch_ok,
        "dirac_gmres_vs_mi_rel_err": gmres_rel_err,
        "dirac_gmres_vs_mi_direct_err": gmres_dir_err,
        "dirac_gmres_vs_mi_spin_up_err": gmres_sup_err,
        "dirac_gmres_vs_mi_spin_down_err": gmres_sdn_err,
        "dirac_gmres_vs_mi_pol_err": gmres_pol_err,
        "dirac_se_vs_mi_rel_err": se_rel_err,
        "dirac_se_vs_mi_direct_err": se_dir_err,
        "dirac_se_vs_mi_spin_up_err": se_sup_err,
        "dirac_se_vs_mi_spin_down_err": se_sdn_err,
        "dirac_se_vs_mi_pol_err": se_pol_err,
        "iterative_solvers_ok": iter_ok,
        "magnetic_optical_theorem_err": mag_opt_err,
        "xmcd_flip_rel_err": xmcd_flip_err,
        "xmcd_l3_l2_opposite_sign": l3_l2_opp,
        "xmcd_noncollinear_rot_err": mag_rot_err,
        "magnetic_ok": mag_ok,
        "lsda_xmcd_flip_rel_err": lsda_flip_err,
        "lsda_sum_rule_m_orb": lsda_sr.m_orb_mu_b,
        "lsda_sum_rule_m_spin_eff": lsda_sr.m_spin_eff_mu_b,
        "lsda_ok": lsda_ok,
    }
