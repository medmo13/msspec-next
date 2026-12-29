"""Unit tests for Cluster, cutters, and exact finite-cluster SETEQS."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from msspec.cluster import (
    Cluster,
    EmptySphere,
    cut_cone,
    cut_cylinder,
    cut_plane,
    cut_sphere,
    get_atom_index,
    hemispherical_cluster,
    seteqs_cluster,
)


def test_cluster_no_ase_monkey_patch() -> None:
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
    assert not hasattr(atoms, "absorber")
    clu = Cluster(atoms=atoms, absorber=0, mean_square_vibration=np.full(len(atoms), 0.005))
    assert len(clu) == len(atoms)
    clu2 = clu.copy()
    clu2.atoms.positions[0, 0] += 1.0
    assert clu.atoms.positions[0, 0] != clu2.atoms.positions[0, 0]


def test_empty_sphere() -> None:
    es = EmptySphere((1.0, 2.0, 3.0))
    assert list(es.numbers) == [0]
    np.testing.assert_allclose(es.positions[0], [1.0, 2.0, 3.0])


def test_hemispherical_cluster_and_cutters() -> None:
    cu = bulk("Cu", "fcc", a=3.61, cubic=True)
    clu = hemispherical_cluster(cu, planes=2, radius=5.0, emitter_symbol="Cu", emitter_plane=0)
    np.testing.assert_allclose(clu.atoms.positions[clu.absorber], [0.0, 0.0, 0.0], atol=1e-12)
    assert np.all(clu.atoms.positions[:, 2] <= 1e-6)
    assert get_atom_index(clu.atoms, 0.0, 0.0, 0.0) == clu.absorber

    sph = cut_sphere(clu.atoms, 3.0)
    assert len(sph) <= len(clu)
    pln = cut_plane(clu.atoms, (0.0, 0.0, 1.0), distance=0.0)
    assert len(pln) == len(clu)
    cyl = cut_cylinder(clu.atoms, 2.5)
    assert len(cyl) <= len(clu)
    cone = cut_cone(clu.atoms, 60.0, axis=(0.0, 0.0, -1.0))
    assert len(cone) >= 1


def test_seteqs_symmetric_vs_noproto() -> None:
    atoms = Atoms(
        symbols=["Cu", "Cu", "Cu", "Cu", "Cu"],
        positions=[
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, -2.0, 0.0],
        ],
    )
    clu = Cluster(atoms=atoms, absorber=0)
    res = seteqs_cluster(clu, thrs_bohr=0.001)
    # Absorber is unique; all 4 equatorial neighbors share one class
    assert len(res.representatives) == 2
    assert res.class_ids[0] != res.class_ids[1]
    assert len(set(res.class_ids[1:].tolist())) == 1

    res_noproto = seteqs_cluster(clu, thrs_bohr=-1.0)
    assert len(res_noproto.representatives) == 5


def test_cluster_validation_errors() -> None:
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
    with pytest.raises(IndexError):
        Cluster(atoms=atoms, absorber=99)
    with pytest.raises(ValueError):
        Cluster(atoms=atoms, absorber=0, mt_radius=np.array([1.0]))
