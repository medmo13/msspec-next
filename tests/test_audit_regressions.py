"""Regression tests for v0.0.19 audit fixes across Fortran, C ABI, and Python."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from msspec.cluster import Cluster
from msspec.config import (
    EIGConfig,
    MeanFreePathModel,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
    TMatrixConfig,
)
from msspec.data import ELECTRON_BE
from msspec.eig import run_eig
from msspec.ped import run_ped, run_ped_dirac, run_ped_multi_emitter
from msspec.phagen import (
    compute_dirac_magnetic_potential_and_tmatrix,
    compute_dirac_potential_and_tmatrix,
    compute_potential_and_tmatrix,
    solve_dirac_phase_shifts,
)
from msspec.phagen_bridge import RadialData, TMatrixData, load_tmatrix_tl
from msspec.results import EnergyScanResult


def _tiny_cu_cluster() -> Cluster:
    return Cluster(
        atoms=Atoms(
            symbols=["Cu"] * 5,
            positions=[
                [0.0, 0.0, 0.0],
                [2.1, 0.0, 1.8],
                [-2.1, 0.0, 1.8],
                [0.0, 2.1, 1.8],
                [0.0, -2.1, 1.8],
            ],
        ),
        absorber=0,
        mean_square_vibration=np.zeros(5),
    )


def _tiny_tmat_rad() -> tuple[np.ndarray, TMatrixData, RadialData]:
    atypes = np.ones(5, dtype=np.int32)
    tmat = TMatrixData(
        k_wave=10.0 + 0.05j,
        lmax_type=np.array([3], dtype=np.int32),
        tl=np.asfortranarray(
            np.array([[0.25 - 0.1j], [0.15 - 0.15j], [0.08 - 0.08j], [0.03 - 0.03j]])
        ),
        n_types=1,
        lmax_global=3,
    )
    rad = RadialData(regular=np.array([0.02 + 0.001j, 0.05 - 0.002j, 0.0j, 0.0j, 0.0j]))
    return atypes, tmat, rad


def test_dirac_phase_shifts_delta_matches_tmatrix() -> None:
    """Real spherical-well phase shifts obey tl = sin(delta) * exp(-i * delta)."""
    nr = 600
    r_mesh = np.linspace(2.2 / nr, 2.2, nr)
    v_well = np.full(nr, -3.5, dtype=np.float64)
    delta, tl = solve_dirac_phase_shifts(r_mesh, v_well, 4.0, 5, nr_limit=False)
    assert float(np.max(np.abs(delta))) > 0.2
    expected_tl = np.sin(delta) * np.exp(-1.0j * delta)
    np.testing.assert_allclose(tl, expected_tl, atol=1e-12, rtol=1e-12)


def test_au_l2_binding_energy_order() -> None:
    """Au (Z=79) L2 binding energy exceeds both Au L3 and Pt (Z=78) L2."""
    au = ELECTRON_BE[79]
    pt = ELECTRON_BE[78]
    assert au["l2"] > au["l3"]
    assert au["l2"] > pt["l2"]
    assert au["l2"] == pytest.approx(13734.0)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "\n1\n1\n",
        "1\n1\n",
        "1\n1\n---- ATOM 1 ----\n",
    ],
)
def test_load_tmatrix_tl_rejects_blank_and_truncated(tmp_path: Path, content: str) -> None:
    """Blank or truncated tmatrix.tl files raise ValueError (never IndexError)."""
    tl_file = tmp_path / "bad.tl"
    tl_file.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_tmatrix_tl(tl_file)


def test_unimplemented_scalar_gmres_mono_and_arnoldi() -> None:
    """Scalar GMRES, MONO IMFP, Block-Arnoldi EIG, and dense zgeev EIG all work."""
    clu = _tiny_cu_cluster()
    atypes, tmat, rad = _tiny_tmat_rad()
    th = np.array([0.0, 30.0])
    ph = np.zeros(2)

    cfg_mi = PEDConfig(
        level="2p",
        kinetic_energy_ev=400.0,
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_gmres = PEDConfig(
        level="2p",
        kinetic_energy_ev=400.0,
        solver=SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_tol=1e-11),
    )
    res_mi = run_ped(clu, atypes, tmat, rad, cfg_mi, th, ph, z_surf=1.8)
    res_gm = run_ped(clu, atypes, tmat, rad, cfg_gmres, th, ph, z_surf=1.8)
    np.testing.assert_allclose(res_gm.cross_section, res_mi.cross_section, rtol=1e-10)

    cfg_mono = PEDConfig(
        level="2p",
        kinetic_energy_ev=400.0,
        solver=SolverConfig(
            algorithm=MSAlgorithm.MI, mean_free_path=MeanFreePathModel.MONO, mfp_ang=2.5
        ),
    )
    res_mono = run_ped(clu, atypes, tmat, rad, cfg_mono, th, ph, z_surf=1.8)
    assert np.all(np.isfinite(res_mono.cross_section))
    assert np.all(res_mono.cross_section > 0.0)

    r_pow = run_eig(clu, atypes, tmat, EIGConfig(method="power", tol=1e-13, max_iter=500))
    r_arn = run_eig(clu, atypes, tmat, EIGConfig(method="arnoldi", tol=1e-13, max_iter=100))
    r_inv = run_eig(clu, atypes, tmat, EIGConfig(method="inversion"))
    np.testing.assert_allclose(r_arn.spectral_radius, r_pow.spectral_radius, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(r_inv.spectral_radius, r_pow.spectral_radius, rtol=1e-10, atol=1e-12)


def test_energy_scan_spin_hdf5_roundtrip_and_multi_emitter_spin(tmp_path: Path) -> None:
    """Spin arrays persist through EnergyScanResult HDF5 and run_ped_multi_emitter."""
    energies = np.array([100.0, 150.0, 200.0])
    direct = np.array([1.0, 1.2, 1.1])
    cross = np.array([1.3, 1.5, 1.4])
    spin_up = np.array([0.7, 0.8, 0.75])
    spin_down = np.array([0.6, 0.7, 0.65])
    spin_pol = np.array([[0.1, 0.0, -0.1], [0.0, 0.05, 0.0], [0.2, 0.15, 0.1]])

    es = EnergyScanResult(
        energies_ev=energies,
        theta_deg=0.0,
        phi_deg=0.0,
        direct_signal=direct,
        cross_section=cross,
        algorithm="Dirac-MI",
        spin_up=spin_up,
        spin_down=spin_down,
        spin_polarization=spin_pol,
    )
    h5_path = es.to_hdf5(tmp_path / "es_spin.h5")
    loaded = EnergyScanResult.from_hdf5(h5_path)
    assert loaded.spin_up is not None
    assert loaded.spin_down is not None
    assert loaded.spin_polarization is not None
    np.testing.assert_array_equal(loaded.spin_up, spin_up)
    np.testing.assert_array_equal(loaded.spin_down, spin_down)
    np.testing.assert_array_equal(loaded.spin_polarization, spin_pol)

    clu = Cluster(
        atoms=Atoms(
            symbols=["Au"] * 5,
            positions=[
                [0.0, 0.0, 0.0],
                [2.88, 0.0, 0.0],
                [-2.88, 0.0, 0.0],
                [0.0, 2.88, 0.0],
                [0.0, -2.88, 0.0],
            ],
        ),
        absorber=0,
    )
    cfg = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=300.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(photon_energy_ev=1253.6, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    th = np.array([0.0, 30.0])
    ph = np.zeros(2)
    res_multi = run_ped_multi_emitter([clu, clu], [0.3, 0.7], cfg, th, ph, lmaxt_override=3)
    assert res_multi.algorithm.startswith("Dirac-")
    assert res_multi.spin_up is not None
    assert res_multi.spin_down is not None
    assert res_multi.spin_polarization is not None
    np.testing.assert_allclose(
        res_multi.spin_up + res_multi.spin_down, res_multi.cross_section, rtol=1e-13
    )


def test_ped_grazing_angle_theta_90_finite() -> None:
    """Grazing emission theta=90.0 does not divide by zero or produce NaN/Inf."""
    clu = _tiny_cu_cluster()
    atypes, tmat, rad = _tiny_tmat_rad()
    th = np.array([89.0, 90.0])
    ph = np.zeros(2)

    cfg_sc = PEDConfig(
        level="2p",
        kinetic_energy_ev=400.0,
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    r_sc = run_ped(clu, atypes, tmat, rad, cfg_sc, th, ph, z_surf=1.8)
    assert np.all(np.isfinite(r_sc.direct_signal))
    assert np.all(np.isfinite(r_sc.cross_section))

    cfg_d = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=300.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(photon_energy_ev=1253.6, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=2),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    clu_d, grp_d, dmat = compute_dirac_potential_and_tmatrix(clu, cfg_d, lmaxt_override=2)
    r_d = run_ped_dirac(clu_d, grp_d, dmat, cfg_d, th, ph)
    assert np.all(np.isfinite(r_d.direct_signal))
    assert np.all(np.isfinite(r_d.cross_section))


def test_dirac_gmres_non_convergence_raises() -> None:
    """Dirac GMRES raises ierr=4 (MSSPEC_ERR_NOT_CONVERGED) instead of silent success."""
    clu = _tiny_cu_cluster()
    cfg = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=300.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        source=SourceConfig(photon_energy_ev=1253.6, polarization=Polarization.CIRCULAR_LEFT),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
        solver=SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=2, gmres_tol=1e-30),
    )
    clu_d, grp_d, dmat = compute_dirac_potential_and_tmatrix(clu, cfg, lmaxt_override=3)
    with pytest.raises(RuntimeError, match=r"ierr=4"):
        run_ped_dirac(clu_d, grp_d, dmat, cfg, np.array([30.0]), np.array([0.0]))


def test_empty_sphere_z0_phagen_stability() -> None:
    """Clusters with a Z=0 empty sphere compute finite potentials and T-matrices."""
    clu = Cluster(
        atoms=Atoms(
            symbols=["Cu", "X", "Cu", "Cu"],
            positions=[
                [0.0, 0.0, 0.0],
                [1.8, 0.0, 1.2],
                [-2.1, 0.0, 1.8],
                [0.0, 2.1, 1.8],
            ],
        ),
        absorber=0,
    )
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=300.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4),
    )
    bundle = compute_potential_and_tmatrix(clu, cfg, lmaxt_override=4)
    assert np.isfinite(bundle.tmatrix.k_wave.real) and np.isfinite(bundle.tmatrix.k_wave.imag)
    assert np.all(np.isfinite(bundle.tmatrix.tl))
    assert np.all(np.isfinite(bundle.radial.regular))


def test_magnetic_dirac_multispecies_bxc_mapping() -> None:
    """Per-element b_xc_ev maps strictly to matching species types in magnetic Dirac mode."""
    clu = Cluster(
        atoms=Atoms(
            symbols=["Fe", "O", "Fe"],
            positions=[[0.0, 0.0, 0.0], [2.1, 0.0, 0.0], [-2.1, 0.0, 0.0]],
        ),
        absorber=0,
    )

    def _run_bxc(b_map: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        cfg = PEDConfig(
            level="2p3/2",
            kinetic_energy_ev=120.0,
            muffin_tin=MuffinTinConfig(relativistic_mode="dirac", b_xc_ev=b_map),
            source=SourceConfig(photon_energy_ev=850.0, polarization=Polarization.CIRCULAR_LEFT),
            tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=2),
        )
        clu_out, grp_out, dmat = compute_dirac_magnetic_potential_and_tmatrix(
            clu, cfg, lmaxt_override=2
        )
        assert dmat.t_mat_mag is not None
        fe_typ = int(grp_out[clu_out.atoms.get_atomic_numbers() == 26][0]) - 1
        o_typ = int(grp_out[clu_out.atoms.get_atomic_numbers() == 8][0]) - 1
        return dmat.t_mat_mag[:, :, fe_typ], dmat.t_mat_mag[:, :, o_typ]

    t_fe_0, t_o_0 = _run_bxc({"Fe": 0.0, "O": 0.0})
    t_fe_mag, t_o_unch = _run_bxc({"Fe": 2.0, "O": 0.0})
    assert float(np.max(np.abs(t_fe_mag - t_fe_0))) > 1e-3
    np.testing.assert_allclose(t_o_unch, t_o_0, atol=1e-12, rtol=1e-12)
