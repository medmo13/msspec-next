"""Unit tests for Layer 0-2 relativistic Dirac core (v0.0.14)."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from msspec.cluster import Cluster
from msspec.config import MuffinTinConfig, PEDConfig, TMatrixConfig
from msspec.phagen import (
    build_cg_matrix,
    compute_dirac_potential_and_tmatrix,
    solve_dirac_phase_shifts,
    solve_radial_phase_shifts,
)


def test_clebsch_gordan_unitarity() -> None:
    """C(kappa, mu | l, m, sigma) must be strictly orthogonal for lmax = 0..8."""
    for lmax in (0, 1, 2, 3, 5, 8):
        cmat = build_cg_matrix(lmax)
        eye = np.eye(cmat.shape[0])
        np.testing.assert_allclose(cmat @ cmat.T, eye, atol=1e-14)
        np.testing.assert_allclose(cmat.T @ cmat, eye, atol=1e-14)


def test_dirac_phase_shifts_optical_theorem_and_nr_limit() -> None:
    """Real potential satisfies optical theorem per kappa; c->inf matches scalar Numerov."""
    nr = 600
    r_mesh = np.linspace(2.2 / nr, 2.2, nr)
    v_well = np.full(nr, -3.5, dtype=np.float64)
    e_ry = 4.0
    lmax = 5

    # Exact NR limit (c -> inf); solve_dirac returns unconjugated stmat = -k * conj(t_l)
    k = np.sqrt(e_ry)
    _, tl_nr = solve_dirac_phase_shifts(r_mesh, v_well, e_ry, lmax, nr_limit=True)
    _, tl_sc = solve_radial_phase_shifts(r_mesh, v_well, e_ry, lmax)
    tl_nr_conv = np.conj(tl_nr) / (-k)
    # kappa list: l=0 -> [0]; l>=1 -> [2*l-1, 2*l] both match scalar l
    np.testing.assert_allclose(tl_nr_conv[0], tl_sc[0], atol=1e-5)
    for ell in range(1, lmax + 1):
        np.testing.assert_allclose(tl_nr[2 * ell - 1], tl_nr[2 * ell], atol=1e-11)
        np.testing.assert_allclose(tl_nr_conv[2 * ell], tl_sc[ell], atol=1e-5)

    # Full Dirac optical theorem per kappa: Im(-stmat) = |stmat|^2 for real V
    _, tl_d = solve_dirac_phase_shifts(r_mesh, v_well, e_ry, lmax, nr_limit=False)
    for ik in range(2 * lmax + 1):
        t = tl_d[ik]
        assert abs(np.imag(-t) - abs(t) ** 2) < 1e-11


def test_dirac_phagen_heavy_atom_spin_orbit_splitting() -> None:
    """Full Dirac phagen produces clear j = l+1/2 vs l-1/2 splitting on Au (Z=79)."""
    atoms = Atoms(
        symbols=["Au", "Au", "Au", "Au", "Au"],
        positions=[
            [0.0, 0.0, 0.0],
            [2.88, 0.0, 0.0],
            [-2.88, 0.0, 0.0],
            [0.0, 2.88, 0.0],
            [0.0, 0.0, 2.88],
        ],
    )
    clu = Cluster(atoms=atoms, absorber=0)
    cfg = PEDConfig(
        level="4f7/2",
        kinetic_energy_ev=300.0,
        muffin_tin=MuffinTinConfig(relativistic_mode="scalar_relativistic"),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=6),
    )
    _, _, dmat = compute_dirac_potential_and_tmatrix(clu, cfg, lmaxt_override=6, nr_limit=False)
    assert np.all(np.isfinite(dmat.tl_kappa))
    # p1/2 (idx 1) vs p3/2 (idx 2) and d3/2 (idx 3) vs d5/2 (idx 4) must differ visibly on Au
    split_p = float(np.abs(dmat.tl_kappa[1, 0] - dmat.tl_kappa[2, 0]))
    split_d = float(np.abs(dmat.tl_kappa[3, 0] - dmat.tl_kappa[4, 0]))
    assert split_p > 1e-3, f"Expected substantial Au p1/2-p3/2 SO splitting, got {split_p}"
    assert split_d > 1e-3, f"Expected substantial Au d3/2-d5/2 SO splitting, got {split_d}"
    assert abs(dmat.rad_plus) > 0.0
