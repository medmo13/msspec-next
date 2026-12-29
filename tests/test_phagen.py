"""Unit tests for pure F2008+ radial phase-shift solver and packaged msspec-phagen."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ase import Atoms

from msspec.cluster import Cluster
from msspec.config import PEDConfig, TMatrixConfig
from msspec.ped import run_ped_from_atoms
from msspec.phagen import (
    compute_potential_and_tmatrix,
    solve_radial_phase_shifts,
    write_phagen_input,
)


def test_radial_phase_shifts_zero_and_optical_theorem() -> None:
    nr = 1000
    r_mesh = np.linspace(2.0 / nr, 2.0, nr)
    d0, t0 = solve_radial_phase_shifts(r_mesh, np.zeros(nr), 3.0, 8)
    assert np.max(np.abs(d0)) <= 1e-10
    assert np.max(np.abs(t0)) <= 1e-10

    k = np.sqrt(3.0)
    _, tw = solve_radial_phase_shifts(r_mesh, np.full(nr, -2.5), 3.0, 8)
    kt = -k * tw
    np.testing.assert_allclose(np.imag(kt), np.abs(kt) ** 2, atol=1e-12)


def test_write_phagen_input_and_end_to_end_tiny(tmp_path: Path) -> None:
    atoms = Atoms(
        symbols=["Mg", "O", "O"],
        positions=[[0.0, 0.0, 0.0], [2.105, 0.0, 0.0], [-2.105, 0.0, 0.0]],
    )
    clu = Cluster(atoms=atoms, absorber=0, mean_square_vibration=np.zeros(3))
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=1199.32,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=6),
    )
    inp = write_phagen_input(clu, cfg, tmp_path / "input.ms", lmaxt_override=6)
    txt = inp.read_text(encoding="utf-8")
    assert "&job" in txt and "edge='l2'" in txt and "Mg" in txt

    bundle = compute_potential_and_tmatrix(clu, cfg, lmaxt_override=6)
    assert len(bundle.cluster) == 3
    assert np.all(np.isfinite(bundle.tmatrix.tl))

    res = run_ped_from_atoms(
        clu, cfg, np.array([0.0, 30.0]), np.array([0.0, 0.0]), lmaxt_override=6
    )
    assert res.cross_section.shape == (2,)
    assert np.all(np.isfinite(res.cross_section))
    assert np.all(res.cross_section > 0.0)
