"""Cluster wrapper, geometry builders, and exact finite-cluster SETEQS equivalence."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from numpy.typing import NDArray

BOHR_TO_ANG = 0.529177210903


def EmptySphere(position: tuple[float, float, float] | NDArray[np.float64]) -> Atoms:
    """Create a single empty sphere (``Z = 0``) for muffin-tin packing."""
    return Atoms(numbers=[0], positions=[np.asarray(position, dtype=np.float64)])


@dataclass(slots=True)
class Cluster:
    """Atomic cluster paired with absorber index and optional per-atom arrays.

    Stores physics attributes without monkey-patching ``ase.Atoms`` or ``ase.Atom``.
    """

    atoms: Atoms
    absorber: int
    mt_radius: NDArray[np.float64] | None = None
    mt_radius_scale: NDArray[np.float64] | None = None
    mean_square_vibration: NDArray[np.float64] | None = None
    forward_angle: NDArray[np.float64] | None = None
    backward_angle: NDArray[np.float64] | None = None
    ra_cutoff: NDArray[np.int32] | None = None
    site_labels: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        n = len(self.atoms)
        if n == 0:
            raise ValueError("Cluster cannot be empty")
        if not (0 <= self.absorber < n):
            raise IndexError(f"absorber index {self.absorber} out of range [0, {n})")
        for name in (
            "mt_radius",
            "mt_radius_scale",
            "mean_square_vibration",
            "forward_angle",
            "backward_angle",
            "ra_cutoff",
        ):
            arr = getattr(self, name)
            if arr is not None and len(arr) != n:
                raise ValueError(f"{name} length {len(arr)} does not match atom count {n}")
        if self.site_labels is not None:
            labels = tuple(str(lbl) for lbl in self.site_labels)
            if len(labels) != n:
                raise ValueError(f"site_labels length {len(labels)} does not match atom count {n}")
            self.site_labels = labels

    def __len__(self) -> int:
        return len(self.atoms)

    def copy(self) -> Cluster:
        """Return a deep copy of the cluster and its optional arrays."""
        return Cluster(
            atoms=self.atoms.copy(),
            absorber=self.absorber,
            mt_radius=None if self.mt_radius is None else self.mt_radius.copy(),
            mt_radius_scale=None if self.mt_radius_scale is None else self.mt_radius_scale.copy(),
            mean_square_vibration=(
                None if self.mean_square_vibration is None else self.mean_square_vibration.copy()
            ),
            forward_angle=None if self.forward_angle is None else self.forward_angle.copy(),
            backward_angle=None if self.backward_angle is None else self.backward_angle.copy(),
            ra_cutoff=None if self.ra_cutoff is None else self.ra_cutoff.copy(),
            site_labels=None if self.site_labels is None else tuple(self.site_labels),
        )

    def to_hdf5(self, path: str | object) -> object:
        """Save ``Cluster`` geometry and per-atom arrays to HDF5 (``msspec_schema_version=1``)."""
        import json
        from pathlib import Path

        import h5py

        out = Path(str(path))
        out.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out, "w") as h5:
            h5.attrs["msspec_schema_version"] = 1
            h5.attrs["absorber"] = int(self.absorber)
            h5.create_dataset("numbers", data=self.atoms.get_atomic_numbers().astype(np.int32))
            h5.create_dataset("positions", data=self.atoms.get_positions().astype(np.float64))
            for name in (
                "mt_radius",
                "mt_radius_scale",
                "mean_square_vibration",
                "forward_angle",
                "backward_angle",
                "ra_cutoff",
            ):
                arr = getattr(self, name)
                if arr is not None:
                    h5.create_dataset(name, data=arr)
            if self.site_labels is not None:
                h5.attrs["site_labels_json"] = json.dumps(list(self.site_labels))
        return out

    @classmethod
    def from_hdf5(cls, path: str | object) -> Cluster:
        """Load a ``Cluster`` previously saved with ``to_hdf5``."""
        import json
        from pathlib import Path

        import h5py

        with h5py.File(Path(str(path)), "r") as h5:
            numbers = np.asarray(h5["numbers"], dtype=np.int32)
            positions = np.asarray(h5["positions"], dtype=np.float64)
            absorber = int(np.asarray(h5.attrs["absorber"]).item())
            labels_raw = h5.attrs.get("site_labels_json")
            site_labels = None if labels_raw is None else tuple(json.loads(str(labels_raw)))
            return cls(
                atoms=Atoms(numbers=numbers, positions=positions),
                absorber=absorber,
                mt_radius=(
                    np.asarray(h5["mt_radius"], dtype=np.float64) if "mt_radius" in h5 else None
                ),
                mt_radius_scale=(
                    np.asarray(h5["mt_radius_scale"], dtype=np.float64)
                    if "mt_radius_scale" in h5
                    else None
                ),
                mean_square_vibration=(
                    np.asarray(h5["mean_square_vibration"], dtype=np.float64)
                    if "mean_square_vibration" in h5
                    else None
                ),
                forward_angle=(
                    np.asarray(h5["forward_angle"], dtype=np.float64)
                    if "forward_angle" in h5
                    else None
                ),
                backward_angle=(
                    np.asarray(h5["backward_angle"], dtype=np.float64)
                    if "backward_angle" in h5
                    else None
                ),
                ra_cutoff=(
                    np.asarray(h5["ra_cutoff"], dtype=np.int32) if "ra_cutoff" in h5 else None
                ),
                site_labels=site_labels,
            )


def get_atom_index(
    atoms: Atoms,
    x: float,
    y: float,
    z: float,
    tol: float = 1e-6,
) -> int:
    """Return the index of the atom closest to ``(x, y, z)`` within ``tol`` Å."""
    pos = atoms.get_positions()
    dists = np.linalg.norm(pos - np.array([x, y, z], dtype=np.float64), axis=1)
    idx = int(np.argmin(dists))
    if float(dists[idx]) > tol:
        raise ValueError(f"No atom within {tol} Å of ({x}, {y}, {z}); nearest is {dists[idx]:.6g}")
    return idx


def center_cluster(atoms: Atoms, absorber_index: int) -> Atoms:
    """Return a copy of ``atoms`` translated so ``absorber_index`` sits at the origin."""
    out = atoms.copy()
    out.translate(-out.positions[absorber_index])
    return out


def _apply_mask(atoms: Atoms, mask: NDArray[np.bool_], absorber: int | None) -> tuple[Atoms, int]:
    if not np.any(mask):
        raise ValueError("Cut removed all atoms")
    indices = np.flatnonzero(mask)
    new_atoms = atoms[indices]
    if absorber is None:
        return new_atoms, 0
    matches = np.flatnonzero(indices == absorber)
    if len(matches) == 0:
        raise ValueError("Cut removed the absorber atom")
    return new_atoms, int(matches[0])


def cut_sphere(
    atoms: Atoms, radius: float, center: tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> Atoms:
    """Retain atoms within ``radius`` Å of ``center``."""
    pos = atoms.get_positions() - np.asarray(center, dtype=np.float64)
    mask = np.linalg.norm(pos, axis=1) <= radius + 1e-8
    return atoms[np.flatnonzero(mask)]


def cut_plane(
    atoms: Atoms,
    normal: tuple[float, float, float],
    distance: float = 0.0,
) -> Atoms:
    """Retain atoms satisfying ``dot(pos, unit(normal)) <= distance``."""
    nvec = np.asarray(normal, dtype=np.float64)
    norm = float(np.linalg.norm(nvec))
    if norm == 0.0:
        raise ValueError("Plane normal cannot be zero")
    nvec = nvec / norm
    proj = atoms.get_positions() @ nvec
    mask = proj <= distance + 1e-8
    return atoms[np.flatnonzero(mask)]


def cut_cylinder(
    atoms: Atoms,
    radius: float,
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Atoms:
    """Retain atoms within radial distance ``radius`` Å of an infinite cylinder."""
    avec = np.asarray(axis, dtype=np.float64)
    avec = avec / np.linalg.norm(avec)
    rel = atoms.get_positions() - np.asarray(center, dtype=np.float64)
    perp = rel - np.outer(rel @ avec, avec)
    mask = np.linalg.norm(perp, axis=1) <= radius + 1e-8
    return atoms[np.flatnonzero(mask)]


def cut_cone(
    atoms: Atoms,
    half_angle_deg: float,
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    apex: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Atoms:
    """Retain atoms inside a cone centered at ``apex`` pointing along ``axis``."""
    avec = np.asarray(axis, dtype=np.float64)
    avec = avec / np.linalg.norm(avec)
    rel = atoms.get_positions() - np.asarray(apex, dtype=np.float64)
    dists = np.linalg.norm(rel, axis=1)
    cos_cut = np.cos(np.deg2rad(half_angle_deg))
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_ang = np.where(dists > 1e-12, (rel @ avec) / dists, 1.0)
    mask = (dists <= 1e-12) | ((rel @ avec) >= -1e-8) & (cos_ang >= cos_cut - 1e-12)
    return atoms[np.flatnonzero(mask)]


def hemispherical_cluster(
    bulk: Atoms,
    planes: int = 3,
    radius: float = 8.0,
    emitter_symbol: str | None = None,
    emitter_plane: int = 0,
) -> Cluster:
    """Build a flat-top hemispherical cluster with emitter placed at ``(0, 0, 0)``.

    Parameters
    ----------
    bulk : ase.Atoms
        Periodic bulk unit cell with surface normal along ``+z``.
    planes : int
        Number of atomic planes below the surface (unused if ``radius`` clips sooner).
    radius : float
        Hemisphere radius in Å.
    emitter_symbol : str | None
        Optional chemical symbol to choose as emitter on ``emitter_plane``.
    emitter_plane : int
        Plane index counting downward from the top surface (``0`` = topmost).
    """
    cell_lengths = np.linalg.norm(bulk.cell.array, axis=1)
    if np.any(cell_lengths < 1e-8):
        raise ValueError("bulk must have a valid 3D cell")
    nx = int(np.ceil((radius + 1.0) / cell_lengths[0])) + 1
    ny = int(np.ceil((radius + 1.0) / cell_lengths[1])) + 1
    nz = max(int(np.ceil((radius + 1.0) / cell_lengths[2])) + 1, planes + 1)

    supercell = bulk.repeat((2 * nx + 1, 2 * ny + 1, nz))
    pos = supercell.get_positions()
    # Group distinct z-planes from top to bottom
    z_rounded = np.round(pos[:, 2], 4)
    unique_z = np.sort(np.unique(z_rounded))[::-1]
    if emitter_plane >= len(unique_z):
        raise ValueError(f"emitter_plane={emitter_plane} exceeds {len(unique_z)} planes")

    top_z = float(unique_z[0])
    target_z = float(unique_z[emitter_plane])
    center_xy = np.mean(pos[:, :2], axis=0)
    cand_mask = np.abs(z_rounded - target_z) < 1e-3
    if emitter_symbol is not None:
        z_target = atomic_numbers[emitter_symbol]
        cand_mask &= supercell.numbers == z_target
    cand_idx = np.flatnonzero(cand_mask)
    if len(cand_idx) == 0:
        raise ValueError(f"No emitter candidate found on plane {emitter_plane}")
    xy_d = np.linalg.norm(pos[cand_idx, :2] - center_xy, axis=1)
    abs_idx = int(cand_idx[int(np.argmin(xy_d))])

    shifted = center_cluster(supercell, abs_idx)
    # Keep flat top at z <= top_z - target_z and hemisphere below emitter
    z_top_rel = top_z - target_z
    z_min_rel = -radius
    p = shifted.get_positions()
    mask = (
        (p[:, 2] <= z_top_rel + 1e-6)
        & (p[:, 2] >= z_min_rel - 1e-6)
        & (np.linalg.norm(p, axis=1) <= radius + 1e-6)
    )
    out_atoms, new_abs = _apply_mask(shifted, mask, abs_idx)
    return Cluster(atoms=out_atoms, absorber=new_abs)


@dataclass(frozen=True, slots=True)
class SeteqsResult:
    """Finite-cluster equivalence classification matching ``phagen``'s ``SETEQS``."""

    class_ids: NDArray[np.int32]
    representatives: NDArray[np.int32]
    positions_bohr: NDArray[np.float64]
    charge_center_shift_bohr: NDArray[np.float64]
    order: NDArray[np.int32]


def seteqs_cluster(
    cluster: Cluster,
    thrs_bohr: float = 0.001,
    z_shift: float = 5.0,
) -> SeteqsResult:
    """Classify finite-cluster atomic equivalence matching ``phagen``'s ``SETEQS``.

    Unlike periodic space-group finders such as ``spglib``, ``phagen`` breaks
    symmetry around the absorber by adding ``z_shift = +5.0`` to its nuclear
    charge, shifting to the shifted nuclear-charge center, snapping coordinates
    with magnitude ``< thrs_bohr`` to zero, and grouping atoms by identical
    ``(Z_self, sorted (Z_neighbor, distance))`` multisets within ``thrs_bohr``.
    """
    pos_bohr = cluster.atoms.get_positions().astype(np.float64) / BOHR_TO_ANG
    charges = cluster.atoms.get_atomic_numbers().astype(np.float64).copy()
    charges[cluster.absorber] += z_shift

    total_q = float(np.sum(charges))
    shift = (charges @ pos_bohr) / total_q if total_q > 0.0 else np.zeros(3, dtype=np.float64)
    shifted = pos_bohr - shift
    shifted[np.abs(shifted) < thrs_bohr] = 0.0

    n = len(cluster)
    z_int = cluster.atoms.get_atomic_numbers().astype(np.int32)
    diff = shifted[:, None, :] - shifted[None, :, :]
    dists = np.linalg.norm(diff, axis=2)

    signatures: list[list[tuple[int, float]]] = []
    for i in range(n):
        nbrs = [(int(z_int[j]), float(dists[i, j])) for j in range(n) if j != i]
        nbrs.sort(key=lambda pair: (pair[0], pair[1]))
        signatures.append(nbrs)

    class_ids = np.full(n, -1, dtype=np.int32)
    reps: list[int] = []
    for i in range(n):
        if class_ids[i] >= 0:
            continue
        cid = len(reps)
        class_ids[i] = cid
        reps.append(i)
        if thrs_bohr < 0.0:
            continue
        sig_i = signatures[i]
        for j in range(i + 1, n):
            if class_ids[j] >= 0 or z_int[j] != z_int[i]:
                continue
            sig_j = signatures[j]
            if all(
                zi == zj and abs(di - dj) <= thrs_bohr
                for (zi, di), (zj, dj) in zip(sig_i, sig_j, strict=True)
            ):
                class_ids[j] = cid

    order = np.argsort(class_ids, kind="stable").astype(np.int32)
    return SeteqsResult(
        class_ids=class_ids,
        representatives=np.asarray(reps, dtype=np.int32),
        positions_bohr=shifted,
        charge_center_shift_bohr=shift,
        order=order,
    )


def _tetra_circumcenter(pts: NDArray[np.float64]) -> tuple[NDArray[np.float64], float] | None:
    """Compute circumcenter and circumradius of a 4-point tetrahedron."""
    a = pts[0]
    m = pts[1:] - a
    det = float(np.linalg.det(m))
    if abs(det) < 1e-10:
        return None
    rhs = 0.5 * np.sum(m * m, axis=1)
    try:
        rel = np.linalg.solve(m, rhs)
    except np.linalg.LinAlgError:
        return None
    center = a + rel
    radius = float(np.linalg.norm(rel))
    if not np.isfinite(radius):
        return None
    return center, radius


def add_empty_spheres(
    cluster: Cluster,
    *,
    min_radius_ang: float = 0.8,
    max_spheres: int = 32,
    min_atom_distance_ang: float = 1.2,
) -> Cluster:
    """Pack ``Z = 0`` empty spheres into interstitial voids via Delaunay circumcenters.

    Useful for open lattices (e.g. ``SiC``, ``GaAs``, ``MoS2``, oxides) to improve
    muffin-tin space filling without overlapping real atoms.
    """
    from scipy.spatial import Delaunay, QhullError

    if min_radius_ang <= 0.0:
        raise ValueError("min_radius_ang must be > 0")
    if max_spheres < 0:
        raise ValueError("max_spheres must be >= 0")
    if min_atom_distance_ang <= 0.0:
        raise ValueError("min_atom_distance_ang must be > 0")

    n_orig = len(cluster)
    if max_spheres == 0 or n_orig < 4:
        return cluster.copy()

    pos = cluster.atoms.get_positions().astype(np.float64)
    centroid = np.mean(pos, axis=0)
    max_r = float(np.max(np.linalg.norm(pos - centroid, axis=1)))

    try:
        tri = Delaunay(pos)
    except QhullError:
        return cluster.copy()

    candidates: list[tuple[float, NDArray[np.float64]]] = []
    for simplex in tri.simplices:
        circ = _tetra_circumcenter(pos[simplex])
        if circ is None:
            continue
        center, rad = circ
        if rad < min_atom_distance_ang:
            continue
        if float(np.linalg.norm(center - centroid)) > max_r + 1e-6:
            continue
        d_atoms = float(np.min(np.linalg.norm(pos - center, axis=1)))
        if d_atoms < min_atom_distance_ang:
            continue
        candidates.append((d_atoms, center))

    candidates.sort(key=lambda item: item[0], reverse=True)
    accepted: list[NDArray[np.float64]] = []
    accepted_r: list[float] = []
    min_es_sep = 2.0 * min_radius_ang

    for d_atoms, center in candidates:
        if len(accepted) >= max_spheres:
            break
        if any(float(np.linalg.norm(center - prev)) < min_es_sep for prev in accepted):
            continue
        accepted.append(center)
        accepted_r.append(d_atoms)

    if not accepted:
        return cluster.copy()

    es_pos = np.asarray(accepted, dtype=np.float64)
    n_es = len(accepted)
    new_numbers = np.concatenate(
        [cluster.atoms.get_atomic_numbers(), np.zeros(n_es, dtype=np.int32)]
    )
    new_positions = np.vstack([pos, es_pos])
    new_atoms = Atoms(numbers=new_numbers, positions=new_positions)

    def _extend_float(arr: NDArray[np.float64] | None, fill: NDArray[np.float64] | float):
        if arr is None:
            return None
        tail = (
            np.full(n_es, float(fill), dtype=np.float64)
            if isinstance(fill, (int, float))
            else np.asarray(fill, dtype=np.float64)
        )
        return np.concatenate([arr, tail])

    mt_rad = _extend_float(cluster.mt_radius, np.asarray(accepted_r, dtype=np.float64))
    mt_scale = _extend_float(cluster.mt_radius_scale, 1.0)
    msv = _extend_float(cluster.mean_square_vibration, 0.0)
    fwd = _extend_float(cluster.forward_angle, 0.0)
    bwd = _extend_float(cluster.backward_angle, 0.0)
    ra_cut = (
        None
        if cluster.ra_cutoff is None
        else np.concatenate([cluster.ra_cutoff, np.zeros(n_es, dtype=np.int32)])
    )
    return Cluster(
        atoms=new_atoms,
        absorber=cluster.absorber,
        mt_radius=mt_rad,
        mt_radius_scale=mt_scale,
        mean_square_vibration=msv,
        forward_angle=fwd,
        backward_angle=bwd,
        ra_cutoff=ra_cut,
    )


def build_slab_emitters(
    slab: Atoms,
    radius: float = 8.0,
    *,
    emitter_symbol: str | None = None,
    max_layers: int | None = None,
    mfp_ang: float = 12.0,
    min_above_surface_ang: float = 1.5,
    sym_tol_ang: float = 0.05,
    layer_tol_ang: float = 0.15,
) -> list[tuple[Cluster, float]]:
    """Build concentric flat-top hemispherical slab-emitter clusters with IMFP weights.

    Enforces the flat-top hemisphere invariant (``z <= z_surf`` and
    ``||r - (x_e, y_e, z_surf)|| <= radius`` with
    ``radius >= d_emitter + min_above_surface_ang``), deduplicates
    symmetry-equivalent emitter sites (combining multiplicities), and returns
    normalized ``[(Cluster, weight), ...]`` pairs with ``sum(weights) == 1``.
    """
    if radius <= 0.0:
        raise ValueError("radius must be > 0")
    if mfp_ang <= 0.0:
        raise ValueError("mfp_ang must be > 0")
    if len(slab) == 0:
        raise ValueError("slab cannot be empty")

    # Tile in-plane if periodic so the hemisphere stays filled around every emitter
    if bool(slab.pbc[0]) or bool(slab.pbc[1]):
        cell = slab.cell.array
        lx = float(np.linalg.norm(cell[0]))
        ly = float(np.linalg.norm(cell[1]))
        nx = int(np.ceil((radius + 1.0) / max(lx, 1e-8))) if bool(slab.pbc[0]) else 0
        ny = int(np.ceil((radius + 1.0) / max(ly, 1e-8))) if bool(slab.pbc[1]) else 0
        work = slab.repeat((2 * nx + 1, 2 * ny + 1, 1))
        # Candidate emitters come from the central periodic tile
        pos_w = work.get_positions()
        center_xy = np.mean(pos_w[:, :2], axis=0)
        d_xy = np.linalg.norm(pos_w[:, :2] - center_xy, axis=1)
        ref_xy = pos_w[int(np.argmin(d_xy)), :2]
        cand_pool = np.flatnonzero(
            (np.abs(pos_w[:, 0] - ref_xy[0]) <= 0.5 * lx + 1e-4)
            & (np.abs(pos_w[:, 1] - ref_xy[1]) <= 0.5 * ly + 1e-4)
        )
    else:
        work = slab.copy()
        pos_w = work.get_positions()
        cand_pool = np.arange(len(work))

    if emitter_symbol is not None:
        z_t = atomic_numbers[emitter_symbol]
        cand_pool = cand_pool[work.numbers[cand_pool] == z_t]
    if cand_pool.size == 0:
        raise ValueError("No matching emitter atoms found in slab")

    z_surf = float(np.max(pos_w[:, 2]))
    # Group candidate emitters by z-layer (top to bottom)
    z_cands = pos_w[cand_pool, 2]
    order = np.argsort(-z_cands)
    layers: list[list[int]] = []
    for idx in cand_pool[order]:
        z_i = float(pos_w[idx, 2])
        if not layers or abs(z_i - float(pos_w[layers[-1][0], 2])) > layer_tol_ang:
            layers.append([int(idx)])
        else:
            layers[-1].append(int(idx))
    if max_layers is not None:
        layers = layers[: max(0, int(max_layers))]

    results: list[tuple[Cluster, float]] = []
    for layer_idxs in layers:
        # Deduplicate symmetry-equivalent sites by rounded sorted neighbor distance signature
        sigs: dict[tuple[object, ...], tuple[int, int, float]] = {}
        for idx in layer_idxs:
            pe = pos_w[idx]
            d_emit = z_surf - float(pe[2])
            if radius < d_emit + min_above_surface_ang - 1e-8:
                continue
            dists = np.linalg.norm(pos_w - pe, axis=1)
            surf_pt = np.array([pe[0], pe[1], z_surf], dtype=np.float64)
            mask = (
                (pos_w[:, 2] <= z_surf + 1e-6)
                & (np.linalg.norm(pos_w - surf_pt, axis=1) <= radius + 1e-6)
                & (dists > 1e-6)
            )
            nbr_d = dists[mask]
            nbr_z = work.numbers[mask]
            pairs = sorted(
                (int(z_n), int(round(float(dn) / sym_tol_ang)))
                for z_n, dn in zip(nbr_z, nbr_d, strict=True)
            )
            sig = (int(work.numbers[idx]), int(round(d_emit / sym_tol_ang)), tuple(pairs[:24]))
            if sig in sigs:
                rep_idx, mult, d_rep = sigs[sig]
                sigs[sig] = (rep_idx, mult + 1, d_rep)
            else:
                sigs[sig] = (idx, 1, d_emit)

        for rep_idx, mult, d_emit in sigs.values():
            pe = pos_w[rep_idx]
            surf_center = np.array([pe[0], pe[1], z_surf], dtype=np.float64)
            mask = (pos_w[:, 2] <= z_surf + 1e-6) & (
                np.linalg.norm(pos_w - surf_center, axis=1) <= radius + 1e-6
            )
            sub_atoms, new_abs = _apply_mask(work, mask, rep_idx)
            # Translate emitter to origin while preserving flat-top z_surf >= z_emit
            sub_atoms = center_cluster(sub_atoms, new_abs)
            weight = float(mult) * float(np.exp(-max(0.0, d_emit) / mfp_ang))
            results.append((Cluster(atoms=sub_atoms, absorber=new_abs), weight))

    if not results:
        raise ValueError(
            f"No slab emitters satisfy flat-top hemisphere radius={radius} "
            f">= d_emit + {min_above_surface_ang} Å"
        )
    w_sum = sum(w for _, w in results)
    return [(clu, w / w_sum) for clu, w in results]
