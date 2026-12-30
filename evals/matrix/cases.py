"""Declarative 37-case pairwise differential matrix covering all MsSpec axes."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc100, fcc110, fcc111, fcc211

from msspec.cluster import Cluster, hemispherical_cluster


@dataclass(frozen=True, slots=True)
class MatrixCase:
    """Single differential test case executed against both old MsSpec and msspec-next."""

    name: str
    category: str
    builder: str
    level: str = "2p"
    kinetic_energy_ev: float | None = None
    scan_type: str = "theta"
    angles: tuple[float, ...] = (-60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0)
    fixed_angle: float = 0.0
    photon_energy_ev: float = 1253.6
    source_theta_deg: float = -55.0
    source_phi_deg: float = 0.0
    polarization: str = "none"
    rotate_sample: bool = True
    algorithm: str = "MI"
    scattering_order: int = 3
    exchange_correlation: str = "hedin_lundqvist_complex"
    charge_relaxation: bool = True
    relativistic_mode: str = "non_relativistic"
    radius_overlapping: float = 0.0
    interstitial_potential_ev: float = 0.0
    imaginary_part_ev: float = 0.0
    ionicity: dict[str, float] = field(default_factory=dict)
    noproto: bool = True
    mean_free_path: str = "SeahDench"
    mfp_ang: float | None = None
    uj2_const: float = 0.0
    lmaxt: int = 11
    initl: int = 2
    expected_legacy_bug: str | None = None


def _trim_sphere(atoms: Atoms, absorber_idx: int, radius: float, z_top: float) -> Cluster:
    pos = atoms.positions - atoms.positions[absorber_idx]
    d = np.linalg.norm(pos, axis=1)
    mask = (d <= radius + 1e-6) & (pos[:, 2] <= z_top + 1e-6)
    idx = np.flatnonzero(mask)
    new_abs = int(np.flatnonzero(idx == absorber_idx)[0])
    out = atoms[idx].copy()
    out.translate(-out.positions[new_abs])
    return Cluster(atoms=out, absorber=new_abs, mean_square_vibration=np.zeros(len(out)))


def build_case_cluster(name: str, uj2_const: float = 0.0) -> Cluster:
    """Build deterministic small (7..23 atom) cluster for the given builder name."""
    if name == "mgo_001_p2":
        solid = bulk("MgO", "rocksalt", a=4.21, cubic=True)
        clu = hemispherical_cluster(
            solid, planes=3, radius=4.3, emitter_symbol="Mg", emitter_plane=2
        )
    elif name == "mgo_001_p1":
        solid = bulk("MgO", "rocksalt", a=4.21, cubic=True)
        clu = hemispherical_cluster(
            solid, planes=3, radius=4.3, emitter_symbol="Mg", emitter_plane=1
        )
    elif name == "mgo_001_p0":
        solid = bulk("MgO", "rocksalt", a=4.21, cubic=True)
        clu = hemispherical_cluster(
            solid, planes=3, radius=4.3, emitter_symbol="Mg", emitter_plane=0
        )
    elif name == "cu_001":
        slab = fcc100("Cu", size=(5, 5, 3), a=3.61, vacuum=5.0)
        pos = slab.positions
        z_vals = np.sort(np.unique(np.round(pos[:, 2], 4)))
        cand = np.flatnonzero(np.abs(np.round(pos[:, 2], 4) - z_vals[0]) < 1e-3)
        center_xy = np.mean(pos[:, :2], axis=0)
        abs_i = int(cand[int(np.argmin(np.linalg.norm(pos[cand, :2] - center_xy, axis=1)))])
        clu = _trim_sphere(slab, abs_i, 3.8, float(z_vals[-1] - z_vals[0]))
    elif name == "cu_110":
        slab = fcc110("Cu", size=(4, 4, 4), a=3.61, vacuum=5.0)
        pos = slab.positions
        z_vals = np.sort(np.unique(np.round(pos[:, 2], 4)))
        cand = np.flatnonzero(np.abs(np.round(pos[:, 2], 4) - z_vals[1]) < 1e-3)
        center_xy = np.mean(pos[:, :2], axis=0)
        abs_i = int(cand[int(np.argmin(np.linalg.norm(pos[cand, :2] - center_xy, axis=1)))])
        clu = _trim_sphere(slab, abs_i, 3.7, float(z_vals[-1] - z_vals[1]))
    elif name == "cu_111":
        slab = fcc111("Cu", size=(5, 5, 3), a=3.61, vacuum=5.0)
        pos = slab.positions
        z_vals = np.sort(np.unique(np.round(pos[:, 2], 4)))
        cand = np.flatnonzero(np.abs(np.round(pos[:, 2], 4) - z_vals[0]) < 1e-3)
        center_xy = np.mean(pos[:, :2], axis=0)
        abs_i = int(cand[int(np.argmin(np.linalg.norm(pos[cand, :2] - center_xy, axis=1)))])
        clu = _trim_sphere(slab, abs_i, 3.6, float(z_vals[-1] - z_vals[0]))
    elif name == "cu_211":
        slab = fcc211("Cu", size=(3, 3, 4), a=3.61, vacuum=5.0)
        pos = slab.positions
        z_vals = np.sort(np.unique(np.round(pos[:, 2], 4)))
        z_tgt = z_vals[len(z_vals) // 2 - 1]
        cand = np.flatnonzero(np.abs(np.round(pos[:, 2], 4) - z_tgt) < 1e-3)
        center_xy = np.mean(pos[:, :2], axis=0)
        abs_i = int(cand[int(np.argmin(np.linalg.norm(pos[cand, :2] - center_xy, axis=1)))])
        clu = _trim_sphere(slab, abs_i, 3.5, float(z_vals[-1] - z_tgt))
    elif name == "o_on_cu001":
        slab = fcc100("Cu", size=(3, 3, 2), a=3.61, vacuum=6.0)
        z_top = float(np.max(slab.positions[:, 2]))
        cxy = np.mean(slab.positions[:, :2], axis=0)
        # Put O adsorbate at hollow site 0.9 A above top Cu plane
        o_pos = np.array([[cxy[0], cxy[1], z_top + 0.9]])
        atoms = slab + Atoms("O", positions=o_pos)
        clu = _trim_sphere(atoms, len(atoms) - 1, 3.6, 0.0)
    elif name == "cu3au_l12":
        solid = bulk("Cu", "fcc", a=3.75, cubic=True)
        solid.set_chemical_symbols(["Au", "Cu", "Cu", "Cu"])
        clu = hemispherical_cluster(
            solid, planes=3, radius=3.9, emitter_symbol="Cu", emitter_plane=2
        )
    elif name == "pt_111":
        slab = fcc111("Pt", size=(4, 4, 3), a=3.92, vacuum=5.0)
        pos = slab.positions
        z_vals = np.sort(np.unique(np.round(pos[:, 2], 4)))
        cand = np.flatnonzero(np.abs(np.round(pos[:, 2], 4) - z_vals[0]) < 1e-3)
        center_xy = np.mean(pos[:, :2], axis=0)
        abs_i = int(cand[int(np.argmin(np.linalg.norm(pos[cand, :2] - center_xy, axis=1)))])
        clu = _trim_sphere(slab, abs_i, 4.0, float(z_vals[-1] - z_vals[0]))
    elif name == "mgo_small":
        atoms = Atoms(
            symbols=["Mg", "O", "O", "O", "O", "O"],
            positions=[
                [0.0, 0.0, 0.0],
                [2.105, 0.0, 0.0],
                [-2.105, 0.0, 0.0],
                [0.0, 2.105, 0.0],
                [0.0, -2.105, 0.0],
                [0.0, 0.0, 2.105],
            ],
        )
        clu = Cluster(atoms=atoms, absorber=0, mean_square_vibration=np.zeros(6))
    elif name == "sic_small":
        solid = bulk("SiC", "zincblende", a=4.36, cubic=True)
        clu = hemispherical_cluster(
            solid, planes=4, radius=3.8, emitter_symbol="Si", emitter_plane=1
        )
    else:
        raise ValueError(f"Unknown cluster builder: {name!r}")

    # Trim at most 20 atoms for speed on slab cases while preserving absorber
    if len(clu) > 20:
        pos = clu.atoms.positions - clu.atoms.positions[clu.absorber]
        d = np.linalg.norm(pos, axis=1)
        keep = np.argsort(d)[:20]
        new_abs = int(np.flatnonzero(keep == clu.absorber)[0])
        out = clu.atoms[keep].copy()
        out.translate(-out.positions[new_abs])
        clu = Cluster(atoms=out, absorber=new_abs, mean_square_vibration=np.zeros(len(out)))

    if uj2_const > 0.0:
        clu = Cluster(
            atoms=clu.atoms.copy(),
            absorber=clu.absorber,
            mean_square_vibration=np.full(len(clu), float(uj2_const), dtype=np.float64),
        )
    return clu


MATRIX_CASES: list[MatrixCase] = [
    # --- Surface orientations & geometries ---
    MatrixCase("mgo_001_p2", "surface", "mgo_001_p2", level="2p", kinetic_energy_ev=1199.32),
    MatrixCase("mgo_001_p1", "surface", "mgo_001_p1", level="2p", kinetic_energy_ev=1199.32),
    MatrixCase("mgo_001_p0", "surface", "mgo_001_p0", level="2p", kinetic_energy_ev=1199.32),
    MatrixCase("cu_001", "surface", "cu_001", level="2p3/2", kinetic_energy_ev=316.4),
    MatrixCase("cu_110", "surface", "cu_110", level="2p3/2", kinetic_energy_ev=316.4),
    MatrixCase("cu_111", "surface", "cu_111", level="2p3/2", kinetic_energy_ev=316.4),
    MatrixCase("cu_211", "surface", "cu_211", level="2p3/2", kinetic_energy_ev=316.4),
    MatrixCase("o_on_cu001", "surface", "o_on_cu001", level="1s", kinetic_energy_ev=720.0),
    MatrixCase("cu3au_l12", "surface", "cu3au_l12", level="2p", kinetic_energy_ev=316.4),
    MatrixCase("pt_111_4f", "surface", "pt_111", level="4f5/2", kinetic_energy_ev=1180.0),
    MatrixCase("sic_001", "surface", "sic_small", level="2p", kinetic_energy_ev=1150.0),
    # --- Scan types & detector modes ---
    MatrixCase(
        "mgo_phi_scan",
        "scan",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        scan_type="phi",
        angles=(0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 270.0),
        fixed_angle=45.0,
    ),
    MatrixCase(
        "mgo_rot_detector",
        "scan",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        rotate_sample=False,
    ),
    MatrixCase(
        "mgo_grazing",
        "scan",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        angles=(0.0, 20.0, 40.0, 60.0, 72.0, 78.0),
    ),
    MatrixCase(
        "mgo_offnormal_src",
        "scan",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        source_theta_deg=-30.0,
        source_phi_deg=45.0,
    ),
    MatrixCase(
        "mgo_neg_theta",
        "scan",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        angles=(-70.0, -55.0, -40.0, -25.0, -10.0, 0.0),
    ),
    # --- Polarizations & core levels ---
    MatrixCase(
        "mgo_lin_p",
        "polarization",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        polarization="linear_qoz",
    ),
    MatrixCase(
        "mgo_lin_s",
        "polarization",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        polarization="linear_xoy",
    ),
    MatrixCase(
        "mgo_1s",
        "polarization",
        "mgo_small",
        level="1s",
        kinetic_energy_ev=500.0,
        photon_energy_ev=1803.0,
    ),
    MatrixCase("mgo_2p32", "polarization", "mgo_small", level="2p3/2", kinetic_energy_ev=500.0),
    MatrixCase(
        "mgo_2p_high_e",
        "solvers",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=2500.0,
        photon_energy_ev=2560.0,
        lmaxt=11,
    ),
    MatrixCase(
        "mgo_algo_se",
        "solvers",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        algorithm="SE",
        scattering_order=3,
    ),
    # --- phagen potential & scattering knobs ---
    MatrixCase(
        "mgo_xc_hdrel",
        "phagen",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        exchange_correlation="hedin_lundqvist_real",
    ),
    MatrixCase(
        "mgo_xc_dh",
        "phagen",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        exchange_correlation="dirac_hara",
    ),
    MatrixCase(
        "mgo_xc_xalpha",
        "phagen",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        exchange_correlation="xalpha",
    ),
    MatrixCase(
        "mgo_no_charelx",
        "phagen",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        charge_relaxation=False,
    ),
    MatrixCase(
        "mgo_sr",
        "phagen",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        relativistic_mode="scalar_relativistic",
    ),
    MatrixCase(
        "mgo_ovlp_010",
        "phagen",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        radius_overlapping=0.10,
    ),
    MatrixCase(
        "mgo_vint_10",
        "phagen",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        interstitial_potential_ev=10.0,
    ),
    MatrixCase(
        "mgo_vint_15",
        "phagen",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        interstitial_potential_ev=15.0,
    ),
    MatrixCase(
        "mgo_ionicity",
        "phagen",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        ionicity={"Mg": 2.0, "O": -2.0},
    ),
    MatrixCase(
        "mgo_noproto_false",
        "phagen",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        noproto=False,
    ),
    MatrixCase(
        "mgo_gamma_2",
        "phagen",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        imaginary_part_ev=2.0,
    ),
    # --- Vibrations, inelastic damping & solvers ---
    MatrixCase(
        "mgo_dw_on", "vibrations", "mgo_small", level="2p", kinetic_energy_ev=500.0, uj2_const=0.008
    ),
    MatrixCase(
        "mgo_mfp_numeric",
        "vibrations",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        mean_free_path="numeric",
        mfp_ang=10.0,
    ),
    MatrixCase(
        "mgo_mfp_off",
        "vibrations",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=500.0,
        mean_free_path="off",
    ),
    MatrixCase(
        "mgo_low_e",
        "solvers",
        "mgo_small",
        level="2p",
        kinetic_energy_ev=120.0,
        photon_energy_ev=175.0,
        lmaxt=9,
    ),
]
