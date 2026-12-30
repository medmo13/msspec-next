"""Unit tests for pure F2008+ radial phase-shift solver and packaged msspec-phagen."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from msspec.cluster import Cluster
from msspec.config import (
    MSAlgorithm,
    MuffinTinConfig,
    ParityMode,
    PEDConfig,
    SolverConfig,
    TMatrixConfig,
)
from msspec.ped import run_ped_from_atoms
from msspec.phagen import (
    compute_potential_and_tmatrix,
    solve_radial_phase_shifts,
    write_phagen_input,
)


def _load_tl_sr_ref(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    nat = int(lines[0].split()[0])
    lmax_t: list[int] = []
    idx = 1
    while len(lmax_t) < nat:
        lmax_t.extend(int(x) for x in lines[idx].split())
        idx += 1
    tl = np.zeros((max(lmax_t) + 1, nat), dtype=np.complex128)
    for a in range(nat):
        idx += 1
        for l_idx in range(lmax_t[a] + 1):
            parts = lines[idx].split()
            tl[l_idx, a] = complex(float(parts[2]), -float(parts[3]))
            idx += 1
    return tl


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


def test_scalar_relativistic_and_dynamic_lmax_mode() -> None:
    oracle_mgo = Path(__file__).resolve().parents[2] / "rebuild_MI" / "old_lmax11" / "MgO"
    if not oracle_mgo.exists():
        pytest.skip("local rebuild_MI MgO oracle not present")
    lines = (oracle_mgo / "calc/input/input.ms").read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if "Computes the T-matrix" in ln) + 1
    syms: list[str] = []
    pos: list[list[float]] = []
    for ln in lines[start:]:
        parts = ln.split()
        if not parts:
            continue
        if parts[0] == "-1":
            break
        syms.append(parts[0])
        pos.append([float(parts[2]), float(parts[3]), float(parts[4])])
    clu = Cluster(atoms=Atoms(symbols=syms, positions=pos), absorber=0)
    old_line = next(
        ln
        for ln in (oracle_mgo / "calc/output/results.dat").read_text().splitlines()
        if len(ln.split()) == 6 and ln.split()[0] == "3"
    )
    ke_ev = float(old_line.split()[3])

    cfg_sr = PEDConfig(
        level="2p1/2",
        kinetic_energy_ev=ke_ev,
        muffin_tin=MuffinTinConfig(relativistic_mode="scalar_relativistic"),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=11),
        solver=SolverConfig(algorithm=MSAlgorithm.MI, parity_mode=ParityMode.LEGACY_COMPAT),
    )
    b_sr = compute_potential_and_tmatrix(clu, cfg_sr, lmaxt_override=11)
    assert np.all(np.isfinite(b_sr.tmatrix.tl))
    tl_sr_ref = _load_tl_sr_ref(oracle_mgo / "calc/output/div/tl-sr.dat")
    rel_err = float(np.linalg.norm(b_sr.tmatrix.tl - tl_sr_ref) / np.linalg.norm(tl_sr_ref))
    assert rel_err < 1e-5

    cfg_dyn = PEDConfig(
        level="2p1/2",
        kinetic_energy_ev=ke_ev,
        tmatrix=TMatrixConfig(lmax_mode="max_ke", lmaxt=25),
    )
    b_dyn = compute_potential_and_tmatrix(clu, cfg_dyn)
    assert np.all(np.isfinite(b_dyn.tmatrix.tl))
    assert int(b_dyn.tmatrix.lmax_type.min()) >= 1
    assert int(b_dyn.tmatrix.lmax_type.max()) <= 25


def test_seteqs_noproto_false_preserves_cu001_symmetry() -> None:
    """1e-14 A jitter on Cu(001) with noproto=False preserves exact 4-fold T-matrix symmetry."""
    from evals.matrix.cases import build_case_cluster

    clu = build_case_cluster("cu_001")
    rng = np.random.default_rng(42)
    pos_j = clu.atoms.positions + rng.uniform(-1e-14, 1e-14, size=clu.atoms.positions.shape)
    clu_j = Cluster(
        atoms=Atoms(numbers=clu.atoms.numbers, positions=pos_j),
        absorber=clu.absorber,
        mean_square_vibration=np.zeros(len(clu)),
    )
    cfg = PEDConfig(
        level="2p3/2",
        kinetic_energy_ev=316.4,
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=11),
    )
    b = compute_potential_and_tmatrix(clu_j, cfg, noproto=False, lmaxt_override=11)
    # 4 symmetry-equivalent second-layer Cu atoms above the emitter share one class & T-matrix
    pos = b.cluster.atoms.positions
    eq_idx = np.flatnonzero(np.abs(pos[:, 2] - 1.805) < 0.05)
    assert eq_idx.size == 4
    types_eq = b.atom_types_1based[eq_idx]
    assert np.all(types_eq == types_eq[0])
    ref_tl = b.tmatrix.tl[:, types_eq[0] - 1]
    for typ in types_eq[1:]:
        err = float(np.linalg.norm(b.tmatrix.tl[:, typ - 1] - ref_tl) / np.linalg.norm(ref_tl))
        assert err < 1e-12, f"4-fold symmetry broken on Cu(001) type {typ}: err={err:.3e}"
