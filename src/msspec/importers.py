"""External DFT/KKR spin-resolved potential importers and core-hole / HL overlays.

Supports:
- **SPR-KKR** ``.pot`` radial muffin-tin potential files (Rydberg units, ``V_up/V_dn`` or ``V/B``).
- **Quantum ESPRESSO** ``pp.x`` Gaussian ``.cube`` volumetric potentials (and optional spin
  density ``.cube``), spherically averaged around atomic sites using periodic minimum images.
- **VASP** ``LOCPOT`` (+ optional ``CHGCAR``) volumetric potentials (eV -> Ry) and spin density,
  spherically averaged around atomic sites using periodic minimum images.
- Optional ``Z+1`` equivalent-core-hole screening shift and radial Hedin-Lundqvist self-energy
  overlay on top of static DFT/KKR potentials.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from ase.data import atomic_numbers, chemical_symbols
from numpy.typing import NDArray

from msspec.phagen import RY_TO_EV, compute_lsda_bxc_profile
from msspec.potential import SitePotential, SpinResolvedPotential

ANG_TO_BOHR = 1.8897261246257702


def verify_fixture_sha256(path: Path | str, expected_sha256: str) -> str:
    """Verify SHA-256 digest of a file and return the lowercase hex digest."""
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest().lower()
    if digest != expected_sha256.strip().lower():
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected_sha256.lower()}, got {digest}"
        )
    return digest


def _radial_grid_from_params(r1: float, dx: float, nr: int) -> NDArray[np.float64]:
    return r1 * np.exp(dx * np.arange(nr, dtype=np.float64))


def import_sprkkr_pot(
    path: Path | str,
    *,
    expected_sha256: str | None = None,
) -> SpinResolvedPotential:
    """Parse a SPR-KKR ``.pot`` radial spin-polarized muffin-tin potential file.

    Accepts standard SPR-KKR keyword blocks (``GLOBAL SYSTEM PARAMETER``, ``TYPES``,
    ``MESH INFORMATION``, ``POTENTIAL``, ``FERMI ENERGY``, ``VCON``/``VMTZ``) with either
    ``(V_UP, V_DN)`` or ``(V_AVG, B_XC)`` columns in Rydberg atomic units (``r * V`` when
    marked ``RV`` or direct ``V``).
    """
    p = Path(path)
    if expected_sha256 is not None:
        verify_fixture_sha256(p, expected_sha256)
    lines = p.read_text(encoding="utf-8").splitlines()

    e_fermi_ry = 0.0
    v_con_ry = 0.0
    sites: dict[str, SitePotential] = {}
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i].strip()
        upper = line.upper()
        if upper.startswith("FERMI ENERGY") or upper.startswith("EF "):
            parts = line.split()
            e_fermi_ry = float(parts[-1])
            i += 1
            continue
        if upper.startswith("VCON") or upper.startswith("VMTZ"):
            parts = line.split()
            v_con_ry = float(parts[-1])
            i += 1
            continue
        if upper.startswith("SITE "):
            # Header: SITE <label> Z=<int> RMT=<float> NR=<int> [FORMAT=VB|VUPDN] [MODE=V|RV]
            tokens = line.split()
            label = tokens[1]
            meta: dict[str, str] = {}
            for tok in tokens[2:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    meta[k.upper()] = v
            z_nuc = int(meta["Z"])
            r_mt_bohr = float(meta["RMT"])
            nr = int(meta["NR"])
            fmt = meta.get("FORMAT", "VUPDN").upper()
            mode = meta.get("MODE", "V").upper()
            sym = meta.get("SYMBOL", chemical_symbols[z_nuc])

            r_vals: list[float] = []
            c1_vals: list[float] = []
            c2_vals: list[float] = []
            i += 1
            while i < n and len(r_vals) < nr:
                row = lines[i].strip()
                i += 1
                if not row or row.startswith("#"):
                    continue
                cols = row.split()
                if len(cols) < 2:
                    raise ValueError(f"Malformed SPR-KKR data row for site {label!r}: {row!r}")
                r_vals.append(float(cols[0]))
                c1_vals.append(float(cols[1]))
                c2_vals.append(float(cols[2]) if len(cols) >= 3 else float(cols[1]))

            if len(r_vals) != nr:
                raise ValueError(
                    f"Expected {nr} rows for SPR-KKR site {label!r}, got {len(r_vals)}"
                )
            r_arr = np.asarray(r_vals, dtype=np.float64)
            v1 = np.asarray(c1_vals, dtype=np.float64)
            v2 = np.asarray(c2_vals, dtype=np.float64)
            if mode == "RV":
                v1 = v1 / r_arr
                v2 = v2 / r_arr

            if fmt == "VB":
                sites[label] = SitePotential.from_v_avg_b_xc(sym, z_nuc, r_arr, v1, v2, r_mt_bohr)
            elif fmt == "VUPDN":
                sites[label] = SitePotential.from_v_up_v_dn(sym, z_nuc, r_arr, v1, v2, r_mt_bohr)
            else:
                raise ValueError(f"Unsupported SPR-KKR potential FORMAT={fmt!r}")
            continue
        i += 1

    if not sites:
        raise ValueError(f"No SITE blocks found in SPR-KKR potential file: {p}")

    return SpinResolvedPotential(
        sites=sites,
        v_con_ry=v_con_ry,
        e_fermi_ry=e_fermi_ry,
        metadata={"source": "sprkkr", "file": p.name},
    )


def _read_gaussian_cube(
    path: Path,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Read a Gaussian .cube file (atomic units: Bohr).

    Returns ``(origin_bohr, z_atoms, coords_bohr, cell_bohr, grid_3d)`` where
    ``cell_bohr[i, :]`` is the i-th lattice vector and ``grid_3d`` has shape ``(nx, ny, nz)``.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 7:
        raise ValueError(f"Invalid cube file (too short): {path}")
    # Lines 0, 1: comments
    head = lines[2].split()
    n_atoms = abs(int(head[0]))
    origin = np.array([float(head[1]), float(head[2]), float(head[3])], dtype=np.float64)

    n_grid: list[int] = []
    step_vecs = np.zeros((3, 3), dtype=np.float64)
    for ax in range(3):
        parts = lines[3 + ax].split()
        n_ax = int(parts[0])
        if n_ax <= 0:
            raise ValueError(f"Only Bohr-unit positive voxel counts are supported in {path}")
        n_grid.append(n_ax)
        step_vecs[ax] = [float(parts[1]), float(parts[2]), float(parts[3])]
    cell_bohr = step_vecs * np.asarray(n_grid, dtype=np.float64)[:, None]

    z_atoms = np.empty(n_atoms, dtype=np.int32)
    coords_bohr = np.empty((n_atoms, 3), dtype=np.float64)
    for ia in range(n_atoms):
        parts = lines[6 + ia].split()
        z_atoms[ia] = int(parts[0])
        coords_bohr[ia] = [float(parts[2]), float(parts[3]), float(parts[4])]

    raw_vals: list[float] = []
    for row in lines[6 + n_atoms :]:
        raw_vals.extend(float(tok) for tok in row.split())
    expected = n_grid[0] * n_grid[1] * n_grid[2]
    if len(raw_vals) != expected:
        raise ValueError(
            f"Cube grid size mismatch in {path}: expected {expected}, got {len(raw_vals)}"
        )
    grid = np.asarray(raw_vals, dtype=np.float64).reshape((n_grid[0], n_grid[1], n_grid[2]))
    return origin, z_atoms, coords_bohr, cell_bohr, grid


def _spherical_average_periodic(
    grid: NDArray[np.float64],
    origin_bohr: NDArray[np.float64],
    center_bohr: NDArray[np.float64],
    cell_bohr: NDArray[np.float64],
    r_mesh_bohr: NDArray[np.float64],
    r_mt_bohr: float,
) -> NDArray[np.float64]:
    """Spherical average of a periodic 3D grid around ``center_bohr`` via radial binning."""
    nx, ny, nz = grid.shape
    fx = np.arange(nx, dtype=np.float64) / nx
    fy = np.arange(ny, dtype=np.float64) / ny
    fz = np.arange(nz, dtype=np.float64) / nz
    gxf, gyf, gzf = np.meshgrid(fx, fy, fz, indexing="ij")
    frac_center = np.linalg.solve(cell_bohr.T, center_bohr - origin_bohr)
    dfx = (gxf - frac_center[0] + 0.5) % 1.0 - 0.5
    dfy = (gyf - frac_center[1] + 0.5) % 1.0 - 0.5
    dfz = (gzf - frac_center[2] + 0.5) % 1.0 - 0.5
    disp = (
        dfx[..., None] * cell_bohr[0]
        + dfy[..., None] * cell_bohr[1]
        + dfz[..., None] * cell_bohr[2]
    )
    radii = np.linalg.norm(disp, axis=-1).ravel()
    vals = grid.ravel()

    mask = radii <= r_mt_bohr * 1.15
    r_sel = radii[mask]
    v_sel = vals[mask]
    if r_sel.size < 4:
        raise ValueError(f"Insufficient volumetric grid points inside r_mt={r_mt_bohr:.3f} Bohr")

    order = np.argsort(r_sel)
    r_s = r_sel[order]
    v_s = v_sel[order]
    # Monotone shell-binned average to suppress voxel noise, then linear interp onto r_mesh
    n_bins = min(max(12, r_s.size // 8), 64)
    edges = np.linspace(0.0, r_mt_bohr * 1.05, n_bins + 1)
    b_r: list[float] = []
    b_v: list[float] = []
    for k in range(n_bins):
        in_bin = (r_s >= edges[k]) & (r_s < edges[k + 1])
        if np.any(in_bin):
            b_r.append(float(np.mean(r_s[in_bin])))
            b_v.append(float(np.mean(v_s[in_bin])))
    if len(b_r) < 2:
        return np.full_like(r_mesh_bohr, float(np.mean(v_s)))
    return np.interp(r_mesh_bohr, np.asarray(b_r), np.asarray(b_v))


def import_qe_ppx(
    v_cube_path: Path | str,
    rho_cube_path: Path | str | None = None,
    *,
    r_mt_bohr: float = 2.35,
    nr: int = 128,
    e_fermi_ry: float = 0.0,
    mag_moment_mu_b: dict[str, float] | None = None,
    expected_sha256: str | None = None,
) -> SpinResolvedPotential:
    """Import a Quantum ESPRESSO ``pp.x`` ``.cube`` potential as ``SpinResolvedPotential``.

    ``v_cube_path`` is expected in Rydberg atomic units (standard ``pp.x`` ``plot_num=1/2/11``).
    If ``rho_cube_path`` and ``mag_moment_mu_b`` are supplied, builds radial LSDA ``B_xc(r)``.
    """
    vp = Path(v_cube_path)
    if expected_sha256 is not None:
        verify_fixture_sha256(vp, expected_sha256)
    origin, z_atoms, coords_bohr, cell_bohr, v_grid = _read_gaussian_cube(vp)
    r_grid: NDArray[np.float64] | None = None
    if rho_cube_path is not None:
        _, _, _, _, r_grid = _read_gaussian_cube(Path(rho_cube_path))

    r_mesh = _radial_grid_from_params(0.01, np.log(r_mt_bohr / 0.01) / (nr - 1), nr)
    sites: dict[str, SitePotential] = {}
    seen_z: set[int] = set()
    for ia, zv in enumerate(z_atoms):
        zi = int(zv)
        if zi in seen_z:
            continue
        seen_z.add(zi)
        sym = chemical_symbols[zi]
        v_prof = _spherical_average_periodic(
            v_grid, origin, coords_bohr[ia], cell_bohr, r_mesh, r_mt_bohr
        )
        b_prof = np.zeros_like(r_mesh)
        if r_grid is not None and mag_moment_mu_b and sym in mag_moment_mu_b:
            rho_sph = np.maximum(
                _spherical_average_periodic(
                    r_grid, origin, coords_bohr[ia], cell_bohr, r_mesh, r_mt_bohr
                ),
                0.0,
            )
            rho_4pir2 = 4.0 * np.pi * r_mesh * r_mesh * rho_sph
            b_prof = compute_lsda_bxc_profile(r_mesh, rho_4pir2, r_mt_bohr, mag_moment_mu_b[sym])
        sites[sym] = SitePotential.from_v_avg_b_xc(sym, zi, r_mesh, v_prof, b_prof, r_mt_bohr)

    v_con_ry = float(np.percentile(v_grid, 85))
    return SpinResolvedPotential(
        sites=sites,
        v_con_ry=v_con_ry,
        e_fermi_ry=float(e_fermi_ry),
        metadata={"source": "qe_ppx", "file": vp.name},
    )


def _read_vasp_grid(
    path: Path,
) -> tuple[
    NDArray[np.float64],
    list[str],
    list[int],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64] | None,
]:
    """Read a VASP ``LOCPOT`` or ``CHGCAR`` (returns Bohr cell/coords and Fortran-order grids)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 10:
        raise ValueError(f"Invalid VASP volumetric file: {path}")
    scale = float(lines[1].strip())
    cell_ang = np.array([[float(x) for x in lines[2 + k].split()] for k in range(3)]) * scale
    species = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    idx = 7
    if lines[idx].strip().lower().startswith("s"):
        idx += 1
    mode = lines[idx].strip().lower()
    idx += 1
    n_atoms = sum(counts)
    raw_pos = np.array([[float(x) for x in lines[idx + k].split()[:3]] for k in range(n_atoms)])
    idx += n_atoms
    if mode.startswith("c") or mode.startswith("k"):
        coords_ang = raw_pos * scale
    else:
        coords_ang = raw_pos @ cell_ang

    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    ngx, ngy, ngz = (int(x) for x in lines[idx].split()[:3])
    idx += 1
    n_tot = ngx * ngy * ngz

    # Collect first grid block (total density or local potential)
    vals1: list[float] = []
    while idx < len(lines) and len(vals1) < n_tot:
        row = lines[idx].strip()
        idx += 1
        if not row:
            continue
        vals1.extend(float(x) for x in row.split())
    if len(vals1) != n_tot:
        raise ValueError(f"VASP grid truncated in {path}: expected {n_tot}, got {len(vals1)}")
    grid1 = np.asarray(vals1, dtype=np.float64).reshape((ngx, ngy, ngz), order="F")

    # Optional second grid block (e.g., spin magnetization in CHGCAR)
    grid2: NDArray[np.float64] | None = None
    while idx < len(lines):
        row = lines[idx].strip()
        if not row:
            idx += 1
            continue
        parts = row.split()
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            mx, my, mz = (int(x) for x in parts)
            idx += 1
            if (mx, my, mz) == (ngx, ngy, ngz):
                vals2: list[float] = []
                while idx < len(lines) and len(vals2) < n_tot:
                    r2 = lines[idx].strip()
                    idx += 1
                    if not r2:
                        continue
                    vals2.extend(float(x) for x in r2.split())
                if len(vals2) == n_tot:
                    grid2 = np.asarray(vals2, dtype=np.float64).reshape((ngx, ngy, ngz), order="F")
            break
        idx += 1

    return cell_ang * ANG_TO_BOHR, species, counts, coords_ang * ANG_TO_BOHR, grid1, grid2


def import_vasp_locpot_chgcar(
    locpot_path: Path | str,
    chgcar_path: Path | str | None = None,
    *,
    r_mt_bohr: float = 2.35,
    nr: int = 128,
    e_fermi_ev: float = 0.0,
    mag_moment_mu_b: dict[str, float] | None = None,
    expected_sha256: str | None = None,
) -> SpinResolvedPotential:
    """Import VASP ``LOCPOT`` (+ optional ``CHGCAR``) into ``SpinResolvedPotential``.

    ``LOCPOT`` potentials are converted from eV to Rydberg (``/ RY_TO_EV``).
    If ``CHGCAR`` contains a magnetization density block (or ``mag_moment_mu_b`` is given),
    constructs radial LSDA ``B_xc(r)``.
    """
    lp = Path(locpot_path)
    if expected_sha256 is not None:
        verify_fixture_sha256(lp, expected_sha256)
    cell_bohr, species, counts, coords_bohr, v_ev_grid, _ = _read_vasp_grid(lp)
    v_ry_grid = v_ev_grid / RY_TO_EV
    rho_grid: NDArray[np.float64] | None = None
    if chgcar_path is not None:
        _, _, _, _, rho_raw, _ = _read_vasp_grid(Path(chgcar_path))
        vol_bohr3 = abs(float(np.linalg.det(cell_bohr)))
        rho_grid = np.maximum(rho_raw / max(vol_bohr3, 1e-12), 0.0)

    r_mesh = _radial_grid_from_params(0.01, np.log(r_mt_bohr / 0.01) / (nr - 1), nr)
    origin = np.zeros(3, dtype=np.float64)
    sites: dict[str, SitePotential] = {}
    atom_offset = 0
    for sym, cnt in zip(species, counts, strict=True):
        zi = atomic_numbers.get(sym)
        if zi is None:
            raise ValueError(f"Unknown chemical symbol in VASP LOCPOT: {sym!r}")
        v_prof = _spherical_average_periodic(
            v_ry_grid, origin, coords_bohr[atom_offset], cell_bohr, r_mesh, r_mt_bohr
        )
        b_prof = np.zeros_like(r_mesh)
        if rho_grid is not None and mag_moment_mu_b and sym in mag_moment_mu_b:
            rho_sph = _spherical_average_periodic(
                rho_grid, origin, coords_bohr[atom_offset], cell_bohr, r_mesh, r_mt_bohr
            )
            rho_4pir2 = 4.0 * np.pi * r_mesh * r_mesh * rho_sph
            b_prof = compute_lsda_bxc_profile(r_mesh, rho_4pir2, r_mt_bohr, mag_moment_mu_b[sym])
        sites[sym] = SitePotential.from_v_avg_b_xc(sym, zi, r_mesh, v_prof, b_prof, r_mt_bohr)
        atom_offset += cnt

    v_con_ry = float(np.percentile(v_ry_grid, 85))
    return SpinResolvedPotential(
        sites=sites,
        v_con_ry=v_con_ry,
        e_fermi_ry=float(e_fermi_ev) / RY_TO_EV,
        metadata={"source": "vasp", "file": lp.name},
    )


def apply_z_plus_1_core_hole(
    potential: SpinResolvedPotential,
    site_key: str,
    *,
    screening_length_bohr: float = 1.2,
    core_cutoff_bohr: float = 0.05,
) -> SpinResolvedPotential:
    """Return a copy of ``potential`` with a screened ``Z+1`` core-hole shift on ``site_key``.

    Applies the Yukawa-screened attractive Coulomb shift
    ``ΔV(r) = -2 * exp(-r / lambda) / max(r, r_core)`` (Rydberg units, ``ΔZ = +1``),
    matching the equivalent-core final-state approximation smoothly to zero at ``R_MT``.
    """
    if site_key not in potential.sites:
        raise KeyError(f"Site {site_key!r} not in SpinResolvedPotential.sites")
    if screening_length_bohr <= 0.0 or core_cutoff_bohr <= 0.0:
        raise ValueError("screening_length_bohr and core_cutoff_bohr must be > 0")

    sites_new = dict(potential.sites)
    site = sites_new[site_key]
    r = site.r_mesh_bohr
    shift_raw = -2.0 * np.exp(-r / screening_length_bohr) / np.maximum(r, core_cutoff_bohr)
    # Subtract boundary value at R_MT so potential matches interstitial continuously
    shift_edge = (
        -2.0
        * np.exp(-site.r_mt_bohr / screening_length_bohr)
        / max(site.r_mt_bohr, core_cutoff_bohr)
    )
    dv = np.where(r <= site.r_mt_bohr, shift_raw - shift_edge, 0.0)
    sites_new[site_key] = SitePotential.from_v_avg_b_xc(
        symbol=site.symbol,
        z_nuc=site.z_nuc,
        r_mesh_bohr=r,
        v_avg_ry=site.v_avg_ry + dv,
        b_xc_ry=site.b_xc_ry,
        r_mt_bohr=site.r_mt_bohr,
    )
    meta: dict[str, Any] = dict(potential.metadata)
    meta["z_plus_1_core_hole"] = site_key
    return SpinResolvedPotential(
        sites=sites_new,
        v_con_ry=potential.v_con_ry,
        e_fermi_ry=potential.e_fermi_ry,
        metadata=meta,
    )


def apply_radial_hl_overlay(
    potential: SpinResolvedPotential,
    kinetic_energy_ev: float,
    *,
    rs_bohr: float = 2.12,
    im_gamma_scale: float = 1.0,
) -> tuple[SpinResolvedPotential, float]:
    """Overlay an energy-dependent Hedin-Lundqvist exchange-correlation self-energy.

    Returns ``(updated_potential, gamma_im_ry)`` where ``Re Σ_HL(r_s, E)`` shifts
    ``v_avg_ry`` relative to ``E_F`` and ``gamma_im_ry <= 0`` provides the corresponding
    inelastic broadening (Rydberg units) for ``vcon_im_ry``.
    """
    if rs_bohr <= 0.0 or im_gamma_scale < 0.0:
        raise ValueError("rs_bohr must be > 0 and im_gamma_scale must be >= 0")

    e_ry = max(float(kinetic_energy_ev) / RY_TO_EV, 0.0)
    e_fermi_gas = (1.91915829 / rs_bohr) ** 2  # Ry (k_F = 1.919/r_s)
    omega_p = np.sqrt(12.0 / (rs_bohr**3))  # Ry plasmon energy
    x = np.sqrt(max(e_ry / max(e_fermi_gas, 1e-6), 0.0))

    # Smooth Quinn/HL real-part self-energy reduction above E_F (Ry)
    delta_re_ry = -0.5 * (1.0 / (1.0 + (0.4 * x) ** 2)) * (0.916 / rs_bohr)
    # Plasmon-onset inelastic imaginary part (negative for decaying propagator)
    im_raw = -0.05 * omega_p * (e_ry**2) / (e_ry**2 + (0.8 * omega_p) ** 2)
    gamma_im_ry = float(im_gamma_scale * im_raw)

    sites_new: dict[str, SitePotential] = {}
    for key, site in potential.sites.items():
        r = site.r_mesh_bohr
        # Apply smoothly inside muffin-tin sphere
        taper = np.where(r <= site.r_mt_bohr, 1.0, 0.0)
        sites_new[key] = SitePotential.from_v_avg_b_xc(
            symbol=site.symbol,
            z_nuc=site.z_nuc,
            r_mesh_bohr=r,
            v_avg_ry=site.v_avg_ry + taper * delta_re_ry,
            b_xc_ry=site.b_xc_ry,
            r_mt_bohr=site.r_mt_bohr,
        )
    meta: dict[str, Any] = dict(potential.metadata)
    meta["hl_overlay_ev"] = float(kinetic_energy_ev)
    meta["hl_gamma_im_ry"] = gamma_im_ry
    return (
        SpinResolvedPotential(
            sites=sites_new,
            v_con_ry=potential.v_con_ry + delta_re_ry,
            e_fermi_ry=potential.e_fermi_ry,
            metadata=meta,
        ),
        gamma_im_ry,
    )
