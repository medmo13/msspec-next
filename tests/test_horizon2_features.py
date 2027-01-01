"""Tests for Horizon 2 features (v0.0.26-v0.0.28):
- C ABI v14 descriptor packing and null-pointer safety
- Irregular single-site radial Green's function optical-theorem parity & HL_COMPLEX positivity
- TMatrixConfig.max_tl and TMatrixConfig.tl_threshold truncation with absorber li+1 floor
- VibrationalConfig.use_debye_model 1D Debye MSD & monotonic PED damping
- MuffinTinConfig.hydrogen_radius_ang (Z=1) override and radius sensitivity
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from ase import Atoms

from msspec._capi import EXPECTED_ABI_VERSION, get_capi, pack_phagen_desc
from msspec.cluster import Cluster
from msspec.config import (
    ExchangeCorrelation,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    SolverConfig,
    TMatrixConfig,
    VibrationalConfig,
    debye_mean_square_displacement,
)
from msspec.ped import run_ped, run_ped_dirac, run_ped_from_atoms
from msspec.phagen import (
    compute_dirac_potential_and_tmatrix,
    compute_potential_and_tmatrix,
)
from msspec.xas import XASConfig, run_xas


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


def _cu_h_cluster() -> Cluster:
    return Cluster(
        atoms=Atoms(
            symbols=["Cu", "H", "Cu", "H"],
            positions=[
                [0.0, 0.0, 0.0],
                [1.6, 0.0, 0.0],
                [0.0, 2.55, 0.0],
                [-1.6, 0.0, 0.0],
            ],
        ),
        absorber=0,
    )


def test_cabi_v16_descriptor_and_null_safety() -> None:
    """ABI v17 matches expected version and rejects null descriptor pointers cleanly."""
    capi = get_capi()
    assert EXPECTED_ABI_VERSION == 17
    assert int(capi.lib.msspec_abi_version()) == 17

    coords = np.asfortranarray(np.zeros((3, 2), dtype=np.float64))
    z_arr = np.array([29, 29], dtype=np.int32)
    grp_arr = np.array([1, 2], dtype=np.int32)
    rep_arr = np.array([1, 2], dtype=np.int32)
    ion_arr = np.zeros(101, dtype=np.float64)
    desc, _keep = pack_phagen_desc(
        capi,
        n_atoms=2,
        n_types=2,
        lmaxt=3,
        ihole=4,
        l0i=1,
        charelx_ex=1,
        i_exc_pot=3,
        i_relc=0,
        lmax_mode=0,
        e_kin_ry=10.0,
        gamma_ry=0.0,
        ovlpfac=0.0,
        hydrogen_radius_ang=0.9,
        coords_f=coords,
        z_arr=z_arr,
        grp_arr=grp_arr,
        rep_arr=rep_arr,
        ion_arr=ion_arr,
    )
    desc.coords_ang = capi.ffi.NULL
    lmax_out = np.zeros(2, dtype=np.int32)
    tl_out = np.zeros((4, 2), dtype=np.complex128, order="F")
    rad_out = np.zeros(5, dtype=np.complex128)
    k_re, k_im = capi.ffi.new("double *"), capi.ffi.new("double *")
    vc_re, vc_im = capi.ffi.new("double *"), capi.ffi.new("double *")
    eftr_p = capi.ffi.new("double *")
    ierr = int(
        capi.lib.msspec_phagen_compute(
            desc,
            capi.ffi.cast("int32_t *", lmax_out.ctypes.data),
            k_re,
            k_im,
            capi.ffi.cast("double _Complex *", tl_out.ctypes.data),
            capi.ffi.cast("double _Complex *", rad_out.ctypes.data),
            capi.ffi.NULL,
            vc_re,
            vc_im,
            eftr_p,
        )
    )
    assert ierr != 0


def test_irreg_optical_theorem_and_hl_complex_positivity() -> None:
    """Irregular radial Green's function satisfies HL_REAL optical theorem (<1e-3)
    and keeps HL_COMPLEX XAS strictly positive across 5..150 eV for scalar and Dirac.
    """
    cu = _fcc_cu_13()
    for ek in (5.0, 50.0, 150.0):
        cfg_s = PEDConfig(
            "2p",
            ek,
            MuffinTinConfig(relativistic_mode="non_relativistic"),
            TMatrixConfig(
                exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_REAL,
                lmax_mode="imposed",
                lmaxt=3,
            ),
        )
        cfg_d = PEDConfig(
            "2p",
            ek,
            MuffinTinConfig(relativistic_mode="dirac"),
            TMatrixConfig(
                exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_REAL,
                lmax_mode="imposed",
                lmaxt=3,
            ),
        )
        bs = compute_potential_and_tmatrix(cu, cfg_s, lmaxt_override=3)
        _, _, dm = compute_dirac_potential_and_tmatrix(cu, cfg_d, lmaxt_override=3)

        # Scalar optical theorem: Im(irreg) == |rad|^2 * Im(t_l)
        s_ref_m = (abs(bs.radial.regular[0]) ** 2) * bs.tmatrix.tl[0, 0].imag
        s_ref_p = (abs(bs.radial.regular[1]) ** 2) * bs.tmatrix.tl[2, 0].imag
        assert abs(bs.radial.irreg_minus.imag - s_ref_m) / s_ref_m < 1e-3
        assert abs(bs.radial.irreg_plus.imag - s_ref_p) / s_ref_p < 1e-3

        # Dirac optical theorem against j = l + 1/2 (kappa = -1 -> idx 0, kappa = -3 -> idx 4)
        d_ref_m = (abs(dm.rad_minus) ** 2) * dm.tl_kappa[0, 0].imag
        d_ref_p = (abs(dm.rad_plus) ** 2) * dm.tl_kappa[4, 0].imag
        assert abs(dm.irreg_minus.imag - d_ref_m) / d_ref_m < 1e-5
        assert abs(dm.irreg_plus.imag - d_ref_p) / d_ref_p < 1e-5

    energies = np.array([5.0, 15.0, 50.0, 100.0, 150.0])
    for mode in ("non_relativistic", "dirac"):
        xcfg = XASConfig(
            level="2p",
            muffin_tin=MuffinTinConfig(relativistic_mode=mode),
            tmatrix=TMatrixConfig(
                exchange_correlation=ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX,
                lmax_mode="imposed",
                lmaxt=3,
            ),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = run_xas(cu, xcfg, energies, lmaxt_override=3)
        assert not any("Negative" in str(w.message) for w in caught)
        assert np.all(res.sigma > 0.0)
        assert np.all(res.sigma0 > 0.0)


def test_tmatrix_max_tl_and_threshold_truncation() -> None:
    """max_tl and tl_threshold truncate scatterers, zero tail entries, and keep li+1 on absorber."""
    clu = _cu_h_cluster()
    cfg_full = PEDConfig(
        level="2p",  # li = 1 => absorber floor = 2
        kinetic_energy_ev=300.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=6),
    )
    b_full = compute_potential_and_tmatrix(clu, cfg_full, lmaxt_override=6)
    assert np.all(b_full.tmatrix.lmax_type == 6)

    cfg_cap = PEDConfig(
        level="2p",
        kinetic_energy_ev=300.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=6, max_tl={"Cu": 1, "H": 2}),
    )
    b_cap = compute_potential_and_tmatrix(clu, cfg_cap, lmaxt_override=6)
    # Type 0 is Cu absorber -> clamped to li + 1 = 2; type 1 is H -> 2; type 2 is Cu scatterer -> 1
    assert int(b_cap.tmatrix.lmax_type[0]) == 2
    assert int(b_cap.tmatrix.lmax_type[1]) == 2
    assert int(b_cap.tmatrix.lmax_type[2]) == 1
    assert np.all(b_cap.tmatrix.tl[3:, 0] == 0.0j)
    assert np.all(b_cap.tmatrix.tl[3:, 1] == 0.0j)
    assert np.all(b_cap.tmatrix.tl[2:, 2] == 0.0j)

    cfg_thr = PEDConfig(
        level="2p",
        kinetic_energy_ev=300.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=6, tl_threshold=10.0),
    )
    b_thr = compute_potential_and_tmatrix(clu, cfg_thr, lmaxt_override=6)
    assert int(b_thr.tmatrix.lmax_type[0]) == 2  # absorber floor li+1
    assert int(b_thr.tmatrix.lmax_type[1]) == 0  # scatterer reduced to l=0
    assert np.all(b_thr.tmatrix.tl[1:, 1] == 0.0j)

    # Dirac path respects max_tl & zeroes truncated tl_kappa entries
    cfg_dir = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=300.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=5, max_tl={"Cu": 1, "H": 2}),
    )
    _, _, dm = compute_dirac_potential_and_tmatrix(clu, cfg_dir, lmaxt_override=5)
    assert int(dm.lmax_type[0]) == 2
    assert int(dm.lmax_type[1]) == 2
    assert int(dm.lmax_type[2]) == 1
    assert np.all(dm.tl_kappa[5:, 0] == 0.0j)
    assert np.all(dm.tl_kappa[3:, 2] == 0.0j)


def test_debye_model_msd_and_ped_damping() -> None:
    """Debye MSD matches Cu 0 K / 293 K exact 1D <u_x^2>, zeroes ES (Z=0), and damps PED."""
    # Cu: Z=29, Theta_D=343 K -> 1D <u_x^2> = 0.001669 Å² (0 K), ~0.0059 Å² (293 K)
    msd_0 = debye_mean_square_displacement([29, 0], temperature_k=0.0, debye_temperature_k=343.0)
    msd_293 = debye_mean_square_displacement(
        [29, 0], temperature_k=293.0, debye_temperature_k=343.0
    )
    assert msd_0[1] == 0.0 and msd_293[1] == 0.0
    assert 0.0015 < msd_0[0] < 0.0019
    assert 0.0050 < msd_293[0] < 0.0070
    assert msd_293[0] > msd_0[0]

    cu = _fcc_cu_13()
    th = np.array([0.0, 22.5, 45.0])
    ph = np.zeros(3)
    cfg_0 = PEDConfig(
        level="2p",
        kinetic_energy_ev=400.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4),
        vibrations=VibrationalConfig(
            use_debye_model=True, temperature_k=0.0, debye_temperature_k=343.0
        ),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_rt = PEDConfig(
        level="2p",
        kinetic_energy_ev=400.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4),
        vibrations=VibrationalConfig(
            use_debye_model=True, temperature_k=293.0, debye_temperature_k=343.0
        ),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    cfg_off = PEDConfig(
        level="2p",
        kinetic_energy_ev=400.0,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4),
        vibrations=VibrationalConfig(use_debye_model=False),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    b = compute_potential_and_tmatrix(cu, cfg_off, lmaxt_override=4)
    r_off = run_ped(b.cluster, b.atom_types_1based, b.tmatrix, b.radial, cfg_off, th, ph)
    r_0 = run_ped(b.cluster, b.atom_types_1based, b.tmatrix, b.radial, cfg_0, th, ph)
    r_rt = run_ped(b.cluster, b.atom_types_1based, b.tmatrix, b.radial, cfg_rt, th, ph)

    # Verify exact equivalence with passing debye_mean_square_displacement() explicitly
    cu_explicit = cu.copy()
    cu_explicit.mean_square_vibration = msd_293[0] * np.ones(len(cu), dtype=np.float64)
    b_exp = compute_potential_and_tmatrix(cu_explicit, cfg_off, lmaxt_override=4)
    r_exp = run_ped(
        b_exp.cluster, b_exp.atom_types_1based, b_exp.tmatrix, b_exp.radial, cfg_off, th, ph
    )
    np.testing.assert_allclose(r_rt.cross_section, r_exp.cross_section, rtol=1e-12)
    np.testing.assert_allclose(r_rt.direct_signal, r_exp.direct_signal, rtol=1e-12)

    # Higher temperature produces strictly larger damping shift from the zero-vibration curve
    shift_0 = float(np.linalg.norm(r_0.cross_section - r_off.cross_section))
    shift_rt = float(np.linalg.norm(r_rt.cross_section - r_off.cross_section))
    assert shift_rt > shift_0 > 0.0

    # Dirac path also applies Debye MSD cleanly
    cfg_d = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=400.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=4),
        vibrations=VibrationalConfig(
            use_debye_model=True, temperature_k=293.0, debye_temperature_k=343.0
        ),
        solver=SolverConfig(algorithm=MSAlgorithm.MI),
    )
    c_d, g_d, dm = compute_dirac_potential_and_tmatrix(cu, cfg_d, lmaxt_override=4)
    r_d = run_ped_dirac(c_d, g_d, dm, cfg_d, th, ph)
    assert np.all(np.isfinite(r_d.cross_section)) and np.all(r_d.cross_section > 0.0)


def test_hydrogen_radius_ang_override_on_cuh() -> None:
    """Changing hydrogen_radius_ang on CuH produces finite T-matrices and shifts H scattering."""
    clu = _cu_h_cluster()
    cfg_06 = PEDConfig(
        level="2p",
        kinetic_energy_ev=200.0,
        muffin_tin=MuffinTinConfig(hydrogen_radius_ang=0.6),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
    )
    cfg_11 = PEDConfig(
        level="2p",
        kinetic_energy_ev=200.0,
        muffin_tin=MuffinTinConfig(hydrogen_radius_ang=1.1),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=3),
    )
    b_06 = compute_potential_and_tmatrix(clu, cfg_06, lmaxt_override=3)
    b_11 = compute_potential_and_tmatrix(clu, cfg_11, lmaxt_override=3)
    assert np.all(np.isfinite(b_06.tmatrix.tl))
    assert np.all(np.isfinite(b_11.tmatrix.tl))
    # Type 1 is H (Z=1) -> changing hydrogen muffin-tin radius shifts H t_l
    h_diff = float(np.max(np.abs(b_11.tmatrix.tl[:, 1] - b_06.tmatrix.tl[:, 1])))
    assert h_diff > 1e-3, f"Expected H T-matrix shift > 1e-3, got {h_diff:.3e}"

    res = run_ped_from_atoms(clu, cfg_11, np.array([0.0, 30.0]), np.zeros(2), lmaxt_override=3)
    assert np.all(np.isfinite(res.cross_section)) and np.all(res.cross_section > 0.0)

    with pytest.raises(ValueError, match="hydrogen_radius_ang"):
        MuffinTinConfig(hydrogen_radius_ang=0.0)
