"""Pillar 2 & 4: Hypothesis metamorphic fuzzing and OpenMP thread-determinism tests."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
from ase import Atoms
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.spatial.transform import Rotation

from msspec import (
    AEDConfig,
    Cluster,
    LEEDConfig,
    XASConfig,
    run_aed,
    run_leed,
    run_ped,
    run_xas_point,
)
from msspec.config import (
    DetectorConfig,
    MeanFreePathModel,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
)
from msspec.phagen_bridge import RadialData, TMatrixData


def _synthetic_tmat(lmax: int = 3, scale: float = 0.25) -> tuple[TMatrixData, RadialData]:
    deltas = np.linspace(0.6, 0.05, lmax + 1, dtype=np.float64) * scale
    tl_col = np.exp(1.0j * deltas) * np.sin(deltas)
    tmat = TMatrixData(
        k_wave=5.0 + 0.06j,
        lmax_type=np.array([lmax], dtype=np.int32),
        tl=np.asfortranarray(tl_col[:, None], dtype=np.complex128),
        n_types=1,
        lmax_global=lmax,
    )
    rad = RadialData(regular=np.array([0.04 + 0.01j, 0.07 - 0.005j, 0j, 0j, 0j]))
    return tmat, rad


@st.composite
def _random_cluster(draw: st.DrawFn, min_atoms: int = 3, max_atoms: int = 5) -> Cluster:
    n = draw(st.integers(min_value=min_atoms, max_value=max_atoms))
    coords = [[0.0, 0.0, 0.0]]
    for _ in range(n - 1):
        for _attempt in range(20):
            cand = [
                draw(st.floats(-3.0, 3.0, allow_nan=False, allow_infinity=False)),
                draw(st.floats(-3.0, 3.0, allow_nan=False, allow_infinity=False)),
                draw(st.floats(-1.0, 3.0, allow_nan=False, allow_infinity=False)),
            ]
            if all(np.linalg.norm(np.array(cand) - np.array(c)) >= 1.4 for c in coords):
                coords.append(cand)
                break
        else:
            coords.append([2.2 * len(coords), 0.0, 0.5])
    syms = ["Mg"] + ["O"] * (len(coords) - 1)
    return Cluster(
        atoms=Atoms(symbols=syms, positions=coords),
        absorber=0,
        mean_square_vibration=np.zeros(len(coords)),
    )


@settings(max_examples=12, deadline=None)
@given(
    clu=_random_cluster(3, 5),
    seed=st.integers(0, 10_000),
    euler=st.tuples(
        st.floats(0.0, 360.0),
        st.floats(0.0, 180.0),
        st.floats(0.0, 360.0),
    ),
)
def test_rigid_so3_rotation_invariance_aed(
    clu: Cluster, seed: int, euler: tuple[float, float, float]
) -> None:
    """Isotropic AED without surface attenuation is strictly SO(3)-invariant."""
    tmat, _ = _synthetic_tmat(lmax=3)
    rng = np.random.default_rng(seed)
    rot = Rotation.from_euler("ZYZ", euler, degrees=True)
    # Random outgoing unit directions
    vecs = rng.normal(size=(5, 3))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    th0 = np.rad2deg(np.arccos(np.clip(vecs[:, 2], -1.0, 1.0)))
    ph0 = np.rad2deg(np.arctan2(vecs[:, 1], vecs[:, 0]))

    vecs_r = rot.apply(vecs)
    th_r = np.rad2deg(np.arccos(np.clip(vecs_r[:, 2], -1.0, 1.0)))
    ph_r = np.rad2deg(np.arctan2(vecs_r[:, 1], vecs_r[:, 0]))

    pos_r = rot.apply(clu.atoms.positions)
    clu_r = Cluster(
        atoms=Atoms(numbers=clu.atoms.numbers, positions=pos_r),
        absorber=clu.absorber,
        mean_square_vibration=np.zeros(len(clu)),
    )
    at = np.ones(len(clu), dtype=np.int32)
    cfg = AEDConfig(
        kinetic_energy_ev=300.0, l_emit=0, solver=SolverConfig(algorithm=MSAlgorithm.MI)
    )
    r0 = run_aed(clu, at, tmat, cfg, th0, ph0, iatts=0, idwsph=1)
    rr = run_aed(clu_r, at, tmat, cfg, th_r, ph_r, iatts=0, idwsph=1)
    np.testing.assert_allclose(rr.cross_section, r0.cross_section, rtol=1e-11, atol=1e-13)


@settings(max_examples=12, deadline=None)
@given(clu=_random_cluster(3, 5), seed=st.integers(0, 10_000))
def test_permutation_and_nonzero_absorber_invariance(clu: Cluster, seed: int) -> None:
    """Permuting atom order and moving absorber to index != 0 preserves all spectroscopies."""
    tmat, rad = _synthetic_tmat(lmax=3)
    rng = np.random.default_rng(seed)
    n = len(clu)
    perm = rng.permutation(n)
    if perm[0] == clu.absorber:
        perm[0], perm[-1] = perm[-1], perm[0]
    new_abs = int(np.flatnonzero(perm == clu.absorber)[0])
    assert new_abs != 0

    clu_p = Cluster(
        atoms=clu.atoms[perm],
        absorber=new_abs,
        mean_square_vibration=np.zeros(n),
    )
    at = np.ones(n, dtype=np.int32)
    z_surf = float(np.max(clu.atoms.positions[:, 2]))
    th = np.array([10.0, 35.0])
    ph = np.array([15.0, 125.0])

    # PED
    cfg_p = PEDConfig(
        level="2p",
        kinetic_energy_ev=300.0,
        source=SourceConfig(photon_energy_ev=1253.6, theta_deg=-55.0, phi_deg=12.0),
        detector=DetectorConfig(rotate_sample=False),
    )
    p0 = run_ped(clu, at, tmat, rad, cfg_p, th, ph, z_surf=z_surf)
    pp = run_ped(clu_p, at, tmat, rad, cfg_p, th, ph, z_surf=z_surf)
    np.testing.assert_allclose(pp.cross_section, p0.cross_section, rtol=1e-12)

    # XAS
    x0, _ = run_xas_point(clu, at, tmat, rad, XASConfig(level="2p"), 300.0, z_surf=z_surf)
    xp, _ = run_xas_point(clu_p, at, tmat, rad, XASConfig(level="2p"), 300.0, z_surf=z_surf)
    np.testing.assert_allclose(xp, x0, rtol=1e-12)

    # LEED
    l0 = run_leed(
        clu, at, tmat, LEEDConfig(theta_in_deg=20.0), 300.0, [140.0], [45.0], z_surf=z_surf
    )
    lp = run_leed(
        clu_p, at, tmat, LEEDConfig(theta_in_deg=20.0), 300.0, [140.0], [45.0], z_surf=z_surf
    )
    np.testing.assert_allclose(lp.amplitude, l0.amplitude, rtol=1e-12)

    # AED
    a0 = run_aed(clu, at, tmat, AEDConfig(kinetic_energy_ev=300.0, l_emit=0), th, ph, z_surf=z_surf)
    ap = run_aed(
        clu_p, at, tmat, AEDConfig(kinetic_energy_ev=300.0, l_emit=0), th, ph, z_surf=z_surf
    )
    np.testing.assert_allclose(ap.cross_section, a0.cross_section, rtol=1e-12)


@settings(max_examples=12, deadline=None)
@given(clu=_random_cluster(3, 5))
def test_mirror_reflection_circular_dichroism_symmetry(clu: Cluster) -> None:
    """Reflecting y -> -y and flipping circular_left <-> circular_right with phi -> -phi matches."""
    tmat, rad = _synthetic_tmat(lmax=3)
    pos_m = clu.atoms.positions.copy()
    pos_m[:, 1] *= -1.0
    clu_m = Cluster(
        atoms=Atoms(numbers=clu.atoms.numbers, positions=pos_m),
        absorber=clu.absorber,
        mean_square_vibration=np.zeros(len(clu)),
    )
    at = np.ones(len(clu), dtype=np.int32)
    z_surf = float(np.max(clu.atoms.positions[:, 2]))
    th = np.array([15.0, 40.0])
    ph = np.array([25.0, 110.0])
    cfg_l = PEDConfig(
        level="2p",
        kinetic_energy_ev=300.0,
        source=SourceConfig(
            photon_energy_ev=1253.6,
            theta_deg=-55.0,
            phi_deg=0.0,
            polarization=Polarization.CIRCULAR_LEFT,
        ),
        detector=DetectorConfig(rotate_sample=False),
    )
    cfg_r = PEDConfig(
        level="2p",
        kinetic_energy_ev=300.0,
        source=SourceConfig(
            photon_energy_ev=1253.6,
            theta_deg=-55.0,
            phi_deg=0.0,
            polarization=Polarization.CIRCULAR_RIGHT,
        ),
        detector=DetectorConfig(rotate_sample=False),
    )
    rl = run_ped(clu, at, tmat, rad, cfg_l, th, ph, z_surf=z_surf)
    rr = run_ped(clu_m, at, tmat, rad, cfg_r, th, -ph, z_surf=z_surf)
    np.testing.assert_allclose(rl.cross_section, rr.cross_section, rtol=1e-11)


def test_zero_scatterer_and_large_separation_limits() -> None:
    """t_l=0 on neighbors yields exact direct_signal; R -> 1000*R approaches direct_signal."""
    tmat, rad = _synthetic_tmat(lmax=3)
    pos = np.array([[0.0, 0.0, 0.0], [2.1, 0.0, 0.5], [-1.8, 1.4, 0.6]])
    clu = Cluster(
        atoms=Atoms(symbols=["Mg", "O", "O"], positions=pos),
        absorber=0,
        mean_square_vibration=np.zeros(3),
    )
    # Two atom types: absorber=1 (nonzero), neighbors=2 (zero)
    tl2 = np.asfortranarray(np.column_stack([tmat.tl[:, 0], np.zeros(4, dtype=np.complex128)]))
    tmat0 = TMatrixData(
        k_wave=tmat.k_wave,
        lmax_type=np.array([3, 3], dtype=np.int32),
        tl=tl2,
        n_types=2,
        lmax_global=3,
    )
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=300.0,
        solver=SolverConfig(mean_free_path=MeanFreePathModel.OFF),
    )
    th = np.array([0.0, 30.0, 55.0])
    ph = np.array([0.0, 45.0, 120.0])
    r0 = run_ped(clu, np.array([1, 2, 2], dtype=np.int32), tmat0, rad, cfg, th, ph, iatts=0)
    np.testing.assert_allclose(r0.cross_section, r0.direct_signal, rtol=1e-13)

    clu_far = Cluster(
        atoms=Atoms(symbols=["Mg", "O", "O"], positions=pos * 1000.0),
        absorber=0,
        mean_square_vibration=np.zeros(3),
    )
    rfar = run_ped(clu_far, np.ones(3, dtype=np.int32), tmat, rad, cfg, th, ph, iatts=0)
    np.testing.assert_allclose(rfar.cross_section, rfar.direct_signal, rtol=1e-3)


@settings(max_examples=15, deadline=None)
@given(
    th_deg=st.floats(-75.0, 75.0),
    ph_deg=st.floats(-180.0, 180.0),
    v_int=st.floats(0.0, 20.0),
    pol=st.sampled_from(list(Polarization)),
)
def test_random_valid_inputs_stay_finite_and_nonnegative(
    th_deg: float, ph_deg: float, v_int: float, pol: Polarization
) -> None:
    """Randomized valid detector/source/potential parameters never emit NaN/Inf or negative I."""
    tmat, rad = _synthetic_tmat(lmax=3)
    pos = np.array([[0.0, 0.0, 0.0], [2.1, 0.0, 0.5], [0.0, 2.1, 0.5]])
    clu = Cluster(
        atoms=Atoms(symbols=["Mg", "O", "O"], positions=pos),
        absorber=0,
        mean_square_vibration=np.zeros(3),
    )
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=300.0,
        muffin_tin=MuffinTinConfig(interstitial_potential_ev=v_int),
        source=SourceConfig(photon_energy_ev=1253.6, polarization=pol),
    )
    res = run_ped(clu, np.ones(3, dtype=np.int32), tmat, rad, cfg, [th_deg], [ph_deg])
    assert np.all(np.isfinite(res.cross_section)) and np.all(res.cross_section >= 0.0)
    assert np.all(np.isfinite(res.direct_signal)) and np.all(res.direct_signal >= 0.0)


def test_openmp_thread_determinism_mi_and_ra() -> None:
    """OMP_NUM_THREADS=1 vs 4 (with OPENBLAS_NUM_THREADS=1) agrees to < 1e-13."""
    script = """
import json, numpy as np
from ase.build import bulk
from msspec.cluster import hemispherical_cluster
from msspec.config import MSAlgorithm, PEDConfig, SolverConfig
from msspec.ped import run_ped
from msspec.phagen_bridge import RadialData, TMatrixData
clu = hemispherical_cluster(bulk("MgO", "rocksalt", a=4.212, cubic=True), planes=3, radius=4.3)
ls = np.arange(8, dtype=np.float64)
tl = np.asfortranarray((0.25 * np.exp(-0.2 * ls) * (1.0 - 0.5j))[:, None])
tmat = TMatrixData(
    k_wave=10.0 + 0.08j,
    lmax_type=np.array([7], dtype=np.int32),
    tl=tl,
    n_types=1,
    lmax_global=7,
)
rad = RadialData(regular=np.array([0.004 + 0.0002j, 0.004 - 0.0001j, 0j, 0j, 0j]))
th = np.linspace(-50.0, 50.0, 11); ph = np.zeros_like(th)
at = np.ones(len(clu), dtype=np.int32)
mi = run_ped(
    clu,
    at,
    tmat,
    rad,
    PEDConfig(level="2p", kinetic_energy_ev=500.0, solver=SolverConfig(algorithm=MSAlgorithm.MI)),
    th,
    ph,
).cross_section
ra = run_ped(
    clu,
    at,
    tmat,
    rad,
    PEDConfig(
        level="2p",
        kinetic_energy_ev=500.0,
        solver=SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=4, ra_cutoff=2),
    ),
    th,
    ph,
).cross_section
print(json.dumps({"mi": mi.tolist(), "ra": ra.tolist()}))
"""
    import json

    outputs = []
    for n_thr in ("1", "4"):
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = n_thr
        out = subprocess.check_output([sys.executable, "-c", script], env=env, text=True)
        outputs.append(json.loads(out))
    np.testing.assert_allclose(outputs[1]["mi"], outputs[0]["mi"], rtol=1e-13)
    np.testing.assert_allclose(outputs[1]["ra"], outputs[0]["ra"], rtol=1e-13)
