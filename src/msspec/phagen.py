"""Pure Fortran 2008+ in-memory potential, phase-shift, and radial-integral interface."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols
from numpy.typing import ArrayLike, NDArray

from msspec._capi import get_capi, pack_phagen_desc, raise_for_capi_error
from msspec.cluster import Cluster, seteqs_cluster
from msspec.config import ExchangeCorrelation, PEDConfig, validate_supported_options
from msspec.data import parse_level
from msspec.phagen_bridge import DiracTMatrixData, RadialData, TMatrixData

RY_TO_EV = 13.605693009

_XC_MAP = {
    ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX: "hedin",
    ExchangeCorrelation.HEDIN_LUNDQVIST_REAL: "hdrel",
    ExchangeCorrelation.DIRAC_HARA: "dhrel",
    ExchangeCorrelation.XALPHA: "xalph",
    ExchangeCorrelation.VON_BARTH_HEDIN: "xalph",
}

_XC_CODE = {
    ExchangeCorrelation.XALPHA: 1,
    ExchangeCorrelation.DIRAC_HARA: 2,
    ExchangeCorrelation.HEDIN_LUNDQVIST_REAL: 3,
    ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX: 5,
    ExchangeCorrelation.VON_BARTH_HEDIN: 1,
}

_EDGE_TO_HOLE = {
    "k": 1,
    "k1": 1,
    "l1": 2,
    "l2": 3,
    "l3": 4,
    "m1": 5,
    "m2": 6,
    "m3": 7,
    "m4": 8,
    "m5": 9,
    "n1": 10,
    "n2": 11,
    "n3": 12,
    "n4": 13,
    "n5": 14,
    "n6": 15,
    "n7": 16,
    "o1": 17,
    "o2": 18,
    "o3": 19,
    "o4": 20,
    "o5": 21,
    "o6": 22,
    "o7": 23,
}

_LMAX_MODE_MAP = {
    "true_ke": 2,
    "max_ke": 1,
    "imposed": 0,
}


@dataclass(frozen=True, slots=True)
class PhagenBundle:
    """In-memory potential and scattering outputs from pure F2008+ ``phagen_driver``."""

    cluster: Cluster
    atom_types_1based: NDArray[np.int32]
    tmatrix: TMatrixData
    radial: RadialData
    vcon_ry: complex = 0.0j
    eftr_ry: float = 0.0
    workdir: Path | None = None


def solve_radial_phase_shifts(
    r_mesh: ArrayLike,
    v_pot_ry: ArrayLike,
    e_kin_ry: float,
    lmax: int,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Compute continuum phase shifts and T-matrix elements via pure F2008+ Numerov solver.

    Solves ``u_l''(r) + [k^2 - V(r) - l(l+1)/r^2] u_l(r) = 0`` in Rydberg atomic units
    with ``k = sqrt(e_kin_ry)``, matching at ``R_MT = r_mesh[-1]`` to spherical ``j_l, y_l``.
    """
    r = np.ascontiguousarray(r_mesh, dtype=np.float64)
    v = np.ascontiguousarray(v_pot_ry, dtype=np.float64)
    if r.ndim != 1 or v.shape != r.shape:
        raise ValueError("r_mesh and v_pot_ry must be 1D arrays of equal length")
    if lmax < 0:
        raise ValueError(f"lmax must be >= 0, got {lmax}")
    if e_kin_ry <= 0.0:
        raise ValueError(f"e_kin_ry must be > 0, got {e_kin_ry}")

    delta = np.empty(lmax + 1, dtype=np.float64)
    tl = np.empty(lmax + 1, dtype=np.complex128)
    capi = get_capi()
    ierr = int(
        capi.lib.msspec_radial_phase_shifts(
            int(r.size),
            capi.ffi.cast("double *", r.ctypes.data),
            capi.ffi.cast("double *", v.ctypes.data),
            float(e_kin_ry),
            int(lmax),
            capi.ffi.cast("double *", delta.ctypes.data),
            capi.ffi.cast("double _Complex *", tl.ctypes.data),
        )
    )
    if ierr != 0:
        raise RuntimeError(f"msspec_radial_phase_shifts failed with ierr={ierr}")
    return delta, tl


def write_phagen_input(
    cluster: Cluster,
    config: PEDConfig,
    path: Path | str,
    *,
    noproto: bool = True,
    lmaxt_override: int | None = None,
) -> Path:
    """Write a ``phagen``-format ``input.ms`` file for inspection or external cross-checks."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    _, _, _, xray_name = parse_level(config.level)
    ke_ry = config.kinetic_energy_ev / RY_TO_EV
    potype = _XC_MAP.get(config.tmatrix.exchange_correlation, "hedin")
    lmax_mode = _LMAX_MODE_MAP.get(config.tmatrix.lmax_mode, 0)
    lmaxt = (
        lmaxt_override
        if lmaxt_override is not None
        else (config.tmatrix.lmaxt if config.tmatrix.lmaxt is not None else 19)
    )
    relc = "sr" if config.muffin_tin.relativistic_mode == "scalar_relativistic" else "nr"
    charelx = "ex" if config.muffin_tin.charge_relaxation else "no"
    noproto_str = ".true." if noproto else ".false."

    lines = [
        " &job",
        " version='1.1',",
        " calctype='xpd',",
        " expmode='cis',",
        " coor='angs',",
        " enunit='ryd',",
        " einc=700.0,",
        " esct=580.0,",
        " scangl=0.00,",
        " lambda=0.0,",
        f" emin={ke_ry:.4f},",
        f" emax={ke_ry:.4f},",
        " delta=0.3000,",
        " cip=0.0000,",
        " potgen='in',",
        f" potype='{potype}',",
        f" relc='{relc}',",
        " norman='stdcrm',",
        f" ovlpfac={config.muffin_tin.radius_overlapping:.4f},",
        f" gamma={config.tmatrix.imaginary_part_ev:.2f},",
        f" charelx='{charelx}',",
        " ionzst='neutral',",
        " eikappr=' no',",
        " db=0.01,",
        " optrsh='n',",
        f" rsh={config.muffin_tin.hydrogen_radius_ang:.4g},",
        f" lmax_mode={lmax_mode},",
        f" lmaxt={lmaxt},",
        f" edge='{xray_name}',",
        " edge1='l1',",
        " edge2='l1',",
        " l2h=4,",
        f" noproto= {noproto_str}",
        " &end",
        " c Auto-generated by msspec-next",
        " Computes the T-matrix and radial matrix elements",
        "",
    ]

    atoms = cluster.atoms
    radii = (
        np.zeros(len(atoms), dtype=np.float64) if cluster.mt_radius is None else cluster.mt_radius
    )
    fmt = "{:>10s}{:4d}{:11.6f}{:14.6f}{:14.6f}{:13.4f}"
    abs_line = ""
    other_lines: list[str] = []
    for idx in range(len(atoms)):
        z = int(atoms.numbers[idx])
        sym = "ES" if z == 0 else chemical_symbols[z]
        x, y, zpos = (float(c) for c in atoms.positions[idx])
        line = fmt.format(sym, z, x, y, zpos, float(radii[idx]))
        if idx == cluster.absorber:
            abs_line = line
        else:
            other_lines.append(line)

    lines.append(abs_line)
    lines.extend(other_lines)
    lines.append(f"{-1:10d}{-1:4d}{0:10.0f}{0:9.0f}{0:9.0f}{0:8.0f}")

    for z in sorted(int(v) for v in np.unique(atoms.numbers)):
        sym = chemical_symbols[z] if z > 0 else "ES"
        charge = float(config.muffin_tin.ionicity.get(sym, 0.0))
        lines.append(f"{z:8d}{charge:9.2f}")
    lines.append(f"{-1:8d}")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _extract_mt_type_arrays(
    cluster: Cluster,
    perm_src: list[int],
    eq_order: NDArray[np.int32],
    rep_idx_1based: NDArray[np.int32],
) -> tuple[
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.int32] | None,
]:
    """Permute optional per-atom Cluster arrays and extract per-type MT overrides."""
    rep0 = rep_idx_1based - 1
    mt_r_sorted = (
        None
        if cluster.mt_radius is None
        else np.ascontiguousarray(cluster.mt_radius[perm_src][eq_order], dtype=np.float64)
    )
    mt_s_sorted = (
        None
        if cluster.mt_radius_scale is None
        else np.ascontiguousarray(cluster.mt_radius_scale[perm_src][eq_order], dtype=np.float64)
    )
    mt_r_type = None if mt_r_sorted is None else np.ascontiguousarray(mt_r_sorted[rep0])
    mt_s_type = None if mt_s_sorted is None else np.ascontiguousarray(mt_s_sorted[rep0])
    fwd_sorted = (
        None
        if cluster.forward_angle is None
        else np.ascontiguousarray(cluster.forward_angle[perm_src][eq_order], dtype=np.float64)
    )
    bwd_sorted = (
        None
        if cluster.backward_angle is None
        else np.ascontiguousarray(cluster.backward_angle[perm_src][eq_order], dtype=np.float64)
    )
    ra_sorted = (
        None
        if cluster.ra_cutoff is None
        else np.ascontiguousarray(cluster.ra_cutoff[perm_src][eq_order], dtype=np.int32)
    )
    return mt_r_type, mt_s_type, mt_r_sorted, mt_s_sorted, fwd_sorted, bwd_sorted, ra_sorted


def _apply_tmatrix_truncation(
    lmax_type: NDArray[np.int32],
    tl_arr: NDArray[np.complex128],
    z_types: NDArray[np.int32],
    config: PEDConfig,
    li: int,
    *,
    is_dirac: bool,
    t_mat_mag: NDArray[np.complex128] | None = None,
) -> tuple[NDArray[np.int32], NDArray[np.complex128], NDArray[np.complex128] | None]:
    """Enforce ``TMatrixConfig.max_tl`` and ``TMatrixConfig.tl_threshold`` per atom type.

    Preserves at least ``li + 1`` on the absorber (type 0) so dipole transition channels stay valid,
    and zeros truncated entries beyond each type's effective ``lmax_type[ityp]``.
    """
    max_tl_map = config.tmatrix.max_tl
    thr = config.tmatrix.tl_threshold
    if max_tl_map is None and thr is None:
        return lmax_type, tl_arr, t_mat_mag

    lmax_out = lmax_type.copy()
    tl_out = tl_arr.copy()
    tmag_out = None if t_mat_mag is None else t_mat_mag.copy()
    lmax_global = int(lmax_out.max()) if not is_dirac else int((tl_out.shape[0] - 1) // 2)
    if not is_dirac:
        lmax_global = int(tl_out.shape[0] - 1)

    for ityp in range(int(lmax_out.size)):
        floor_l = (li + 1) if ityp == 0 else 0
        cap = int(lmax_out[ityp])
        sym = "ES" if int(z_types[ityp]) == 0 else chemical_symbols[int(z_types[ityp])]
        if max_tl_map is not None and sym in max_tl_map:
            user_cap = int(max_tl_map[sym])
            if user_cap < 0:
                raise ValueError(f"max_tl[{sym!r}] must be >= 0, got {user_cap}")
            cap = min(cap, max(floor_l, user_cap))
        if thr is not None:
            thr_f = float(thr)
            if thr_f < 0.0:
                raise ValueError(f"tl_threshold must be >= 0, got {thr_f}")
            keep_l = floor_l
            for ell in range(cap, floor_l - 1, -1):
                if is_dirac:
                    if ell == 0:
                        mag = float(abs(tl_out[0, ityp]))
                    else:
                        mag = max(
                            float(abs(tl_out[2 * ell - 1, ityp])),
                            float(abs(tl_out[2 * ell, ityp])),
                        )
                else:
                    mag = float(abs(tl_out[ell, ityp]))
                if mag >= thr_f:
                    keep_l = ell
                    break
            cap = min(cap, keep_l)
        cap = min(cap, lmax_global)
        lmax_out[ityp] = cap
        if is_dirac:
            for ell in range(cap + 1, lmax_global + 1):
                tl_out[2 * ell - 1, ityp] = 0.0j
                tl_out[2 * ell, ityp] = 0.0j
            if tmag_out is not None:
                n_keep = 2 * (cap + 1) * (cap + 1)
                tmag_out[n_keep:, :, ityp] = 0.0j
                tmag_out[:, n_keep:, ityp] = 0.0j
        else:
            if cap + 1 <= lmax_global:
                tl_out[cap + 1 :, ityp] = 0.0j

    return (
        lmax_out,
        np.asfortranarray(tl_out),
        (None if tmag_out is None else np.asfortranarray(tmag_out)),
    )


def compute_potential_and_tmatrix(
    cluster: Cluster,
    config: PEDConfig,
    *,
    workdir: Path | str | None = None,
    keep_workdir: bool = False,
    noproto: bool = True,
    lmaxt_override: int | None = None,
    timeout_s: float = 300.0,
) -> PhagenBundle:
    """Compute muffin-tin potential, T-matrix, and dipole radial integrals in pure F2008+.

    Calls ``msspec_phagen_compute`` inside ``libmsspec_spec.so`` directly in memory
    (zero subprocesses, zero temporary files, zero legacy Fortran 77).
    """
    validate_supported_options(cluster, config)
    _ = (workdir, keep_workdir, timeout_s)
    _, l0i, _, xray_name = parse_level(config.level)
    ihole = _EDGE_TO_HOLE.get(xray_name.strip().lower())
    if ihole is None:
        raise ValueError(f"Unsupported core-hole edge: {xray_name!r}")

    ke_ry = float(config.kinetic_energy_ev) / RY_TO_EV
    gamma_ry = float(config.tmatrix.imaginary_part_ev) / RY_TO_EV
    lmaxt = (
        int(lmaxt_override)
        if lmaxt_override is not None
        else (int(config.tmatrix.lmaxt) if config.tmatrix.lmaxt is not None else 19)
    )
    if lmaxt_override is not None or config.tmatrix.lmax_mode == "imposed":
        lmax_mode_code = 0
    elif config.tmatrix.lmax_mode == "max_ke":
        lmax_mode_code = 1
    else:
        lmax_mode_code = 2
    i_exc_pot = _XC_CODE.get(config.tmatrix.exchange_correlation, 5)
    charelx_ex = 1 if config.muffin_tin.charge_relaxation else 0
    i_relc = 1 if config.muffin_tin.relativistic_mode == "scalar_relativistic" else 0

    # Place absorber at index 0 and match SETEQS equivalence ordering
    pos_orig = cluster.atoms.get_positions().astype(np.float64)
    z_orig = cluster.atoms.get_atomic_numbers().astype(np.int32)
    uj2_orig = (
        np.zeros(len(cluster), dtype=np.float64)
        if cluster.mean_square_vibration is None
        else np.asarray(cluster.mean_square_vibration, dtype=np.float64)
    )
    origin = pos_orig[cluster.absorber].copy()
    perm_src = [cluster.absorber] + [i for i in range(len(cluster)) if i != cluster.absorber]
    atoms_abs0 = Atoms(numbers=z_orig[perm_src], positions=pos_orig[perm_src] - origin)
    clu_abs0 = Cluster(atoms=atoms_abs0, absorber=0, mean_square_vibration=uj2_orig[perm_src])

    seq = seteqs_cluster(clu_abs0)
    if noproto:
        n_atoms = len(clu_abs0)
        eq_order = np.arange(n_atoms, dtype=np.int32)
        groupn_1based = np.arange(1, n_atoms + 1, dtype=np.int32)
        rep_idx_1based = np.arange(1, n_atoms + 1, dtype=np.int32)
    else:
        eq_order = seq.order.astype(np.int32)
        class_sorted = seq.class_ids[eq_order]
        groupn_1based = (class_sorted + 1).astype(np.int32)
        _, first_pos = np.unique(class_sorted, return_index=True)
        rep_idx_1based = (first_pos + 1).astype(np.int32)

    n_atoms = len(clu_abs0)
    n_types = int(rep_idx_1based.size)
    pos_sorted = clu_abs0.atoms.get_positions()[eq_order].astype(np.float64)
    z_sorted = clu_abs0.atoms.get_atomic_numbers()[eq_order].astype(np.int32)
    uj2_sorted = uj2_orig[perm_src][eq_order].astype(np.float64)
    mt_r_type, mt_s_type, mt_r_s, mt_s_s, fwd_s, bwd_s, ra_s = _extract_mt_type_arrays(
        cluster, perm_src, eq_order, rep_idx_1based
    )

    # Pass absorber-centered Angstrom coordinates; phagen_driver converts to Bohr
    # and shifts to the unshifted nuclear-charge center (matching incoor -> seteqs).
    coords_f = np.asfortranarray(pos_sorted.T, dtype=np.float64)
    z_arr = np.ascontiguousarray(z_sorted, dtype=np.int32)
    grp_arr = np.ascontiguousarray(groupn_1based, dtype=np.int32)
    rep_arr = np.ascontiguousarray(rep_idx_1based, dtype=np.int32)

    ion_arr = np.zeros(101, dtype=np.float64)
    for sym, chg in config.muffin_tin.ionicity.items():
        z_sym = atomic_numbers.get(sym)
        if z_sym is not None and 0 <= z_sym <= 100:
            ion_arr[z_sym] = float(chg)

    lmax_type_arr = np.zeros(n_types, dtype=np.int32)
    tl_raw = np.zeros((lmaxt + 1, n_types), dtype=np.complex128, order="F")
    rad_raw = np.zeros(5, dtype=np.complex128)
    irreg_raw = np.zeros(2, dtype=np.complex128)
    capi = get_capi()
    k_re = capi.ffi.new("double *")
    k_im = capi.ffi.new("double *")
    vc_re = capi.ffi.new("double *")
    vc_im = capi.ffi.new("double *")
    eftr_p = capi.ffi.new("double *")
    desc, _keep = pack_phagen_desc(
        capi,
        n_atoms=n_atoms,
        n_types=n_types,
        lmaxt=lmaxt,
        ihole=ihole,
        l0i=l0i,
        charelx_ex=charelx_ex,
        i_exc_pot=i_exc_pot,
        i_relc=i_relc,
        lmax_mode=lmax_mode_code,
        e_kin_ry=ke_ry,
        gamma_ry=gamma_ry,
        ovlpfac=float(config.muffin_tin.radius_overlapping),
        hydrogen_radius_ang=float(config.muffin_tin.hydrogen_radius_ang),
        coords_f=coords_f,
        z_arr=z_arr,
        grp_arr=grp_arr,
        rep_arr=rep_arr,
        ion_arr=ion_arr,
        mt_radius_ang=mt_r_type,
        mt_radius_scale=mt_s_type,
    )
    ierr = int(
        capi.lib.msspec_phagen_compute(
            desc,
            capi.ffi.cast("int32_t *", lmax_type_arr.ctypes.data),
            k_re,
            k_im,
            capi.ffi.cast("double _Complex *", tl_raw.ctypes.data),
            capi.ffi.cast("double _Complex *", rad_raw.ctypes.data),
            capi.ffi.cast("double _Complex *", irreg_raw.ctypes.data),
            vc_re,
            vc_im,
            eftr_p,
        )
    )
    raise_for_capi_error("msspec_phagen_compute", ierr, capi)

    # C API returns outputs directly in the MsSpec propagator convention.
    k_wave = complex(float(k_re[0]), float(k_im[0]))
    tl_ms = np.asfortranarray(tl_raw, dtype=np.complex128)
    z_types = z_sorted[rep_idx_1based - 1]
    lmax_type_arr, tl_ms, _ = _apply_tmatrix_truncation(
        lmax_type_arr, tl_ms, z_types, config, l0i, is_dirac=False
    )
    rad_reg = rad_raw.astype(np.complex128, copy=True)
    tmat = TMatrixData(
        k_wave=k_wave,
        lmax_type=lmax_type_arr,
        tl=tl_ms,
        n_types=n_types,
        lmax_global=lmaxt,
    )
    rad = RadialData(
        regular=rad_reg,
        irreg_minus=complex(irreg_raw[0]),
        irreg_plus=complex(irreg_raw[1]),
    )

    clu_out = Cluster(
        atoms=Atoms(numbers=z_sorted, positions=pos_sorted),
        absorber=0,
        mt_radius=mt_r_s,
        mt_radius_scale=mt_s_s,
        mean_square_vibration=(None if cluster.mean_square_vibration is None else uj2_sorted),
        forward_angle=fwd_s,
        backward_angle=bwd_s,
        ra_cutoff=ra_s,
        site_labels=(
            tuple(cluster.site_labels[perm_src[int(i)]] for i in eq_order)
            if cluster.site_labels is not None
            else None
        ),
    )
    return PhagenBundle(
        cluster=clu_out,
        atom_types_1based=grp_arr,
        tmatrix=tmat,
        radial=rad,
        vcon_ry=complex(float(vc_re[0]), float(vc_im[0])),
        eftr_ry=float(eftr_p[0]),
        workdir=None,
    )


def build_cg_matrix(lmax: int) -> NDArray[np.float64]:
    """Return the exact orthogonal Clebsch-Gordan matrix C(kappa, mu | l, m, sigma)."""
    if lmax < 0:
        raise ValueError(f"lmax must be >= 0, got {lmax}")
    nch = 2 * (lmax + 1) * (lmax + 1)
    cmat = np.empty((nch, nch), dtype=np.float64, order="F")
    capi = get_capi()
    ierr = int(capi.lib.msspec_cg_matrix(int(lmax), capi.ffi.cast("double *", cmat.ctypes.data)))
    if ierr != 0:
        raise RuntimeError(f"msspec_cg_matrix failed with ierr={ierr}")
    return cmat


def solve_dirac_phase_shifts(
    r_mesh: ArrayLike,
    v_pot_ry: ArrayLike,
    e_kin_ry: float,
    lmax: int,
    *,
    z_nuc: int = 0,
    nr_limit: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Compute kappa-resolved phase shifts and T-matrix elements via coupled radial Dirac RK4."""
    r = np.ascontiguousarray(r_mesh, dtype=np.float64)
    v = np.ascontiguousarray(v_pot_ry, dtype=np.float64)
    if r.ndim != 1 or v.shape != r.shape:
        raise ValueError("r_mesh and v_pot_ry must be 1D arrays of equal length")
    if lmax < 0 or e_kin_ry <= 0.0:
        raise ValueError("lmax must be >= 0 and e_kin_ry must be > 0")
    nk = 2 * lmax + 1
    delta = np.empty(nk, dtype=np.float64)
    tl = np.empty(nk, dtype=np.complex128)
    capi = get_capi()
    ierr = int(
        capi.lib.msspec_dirac_phase_shifts(
            int(r.size),
            capi.ffi.cast("double *", r.ctypes.data),
            capi.ffi.cast("double *", v.ctypes.data),
            float(e_kin_ry),
            int(lmax),
            int(z_nuc),
            1 if nr_limit else 0,
            capi.ffi.cast("double *", delta.ctypes.data),
            capi.ffi.cast("double _Complex *", tl.ctypes.data),
        )
    )
    if ierr != 0:
        raise RuntimeError(f"msspec_dirac_phase_shifts failed with ierr={ierr}")
    return delta, tl


def compute_dirac_potential_and_tmatrix(
    cluster: Cluster,
    config: PEDConfig,
    *,
    noproto: bool = True,
    lmaxt_override: int | None = None,
    nr_limit: bool = False,
) -> tuple[Cluster, NDArray[np.int32], DiracTMatrixData]:
    """Compute full muffin-tin potential and kappa-resolved Dirac T-matrix in pure F2008+."""
    validate_supported_options(cluster, config)
    _, l0i, _, xray_name = parse_level(config.level)
    ihole = _EDGE_TO_HOLE.get(xray_name.strip().lower())
    if ihole is None:
        raise ValueError(f"Unsupported core-hole edge: {xray_name!r}")

    ke_ry = float(config.kinetic_energy_ev) / RY_TO_EV
    gamma_ry = float(config.tmatrix.imaginary_part_ev) / RY_TO_EV
    lmaxt = (
        int(lmaxt_override)
        if lmaxt_override is not None
        else (int(config.tmatrix.lmaxt) if config.tmatrix.lmaxt is not None else 11)
    )
    if lmaxt_override is not None or config.tmatrix.lmax_mode == "imposed":
        lmax_mode_code = 0
    elif config.tmatrix.lmax_mode == "max_ke":
        lmax_mode_code = 1
    else:
        lmax_mode_code = 2
    i_exc_pot = _XC_CODE.get(config.tmatrix.exchange_correlation, 5)
    charelx_ex = 1 if config.muffin_tin.charge_relaxation else 0

    pos_orig = cluster.atoms.get_positions().astype(np.float64)
    z_orig = cluster.atoms.get_atomic_numbers().astype(np.int32)
    uj2_orig = (
        np.zeros(len(cluster), dtype=np.float64)
        if cluster.mean_square_vibration is None
        else np.asarray(cluster.mean_square_vibration, dtype=np.float64)
    )
    origin = pos_orig[cluster.absorber].copy()
    perm_src = [cluster.absorber] + [i for i in range(len(cluster)) if i != cluster.absorber]
    atoms_abs0 = Atoms(numbers=z_orig[perm_src], positions=pos_orig[perm_src] - origin)
    clu_abs0 = Cluster(atoms=atoms_abs0, absorber=0, mean_square_vibration=uj2_orig[perm_src])

    seq = seteqs_cluster(clu_abs0)
    if noproto:
        n_atoms = len(clu_abs0)
        eq_order = np.arange(n_atoms, dtype=np.int32)
        groupn_1based = np.arange(1, n_atoms + 1, dtype=np.int32)
        rep_idx_1based = np.arange(1, n_atoms + 1, dtype=np.int32)
    else:
        eq_order = seq.order.astype(np.int32)
        class_sorted = seq.class_ids[eq_order]
        groupn_1based = (class_sorted + 1).astype(np.int32)
        _, first_pos = np.unique(class_sorted, return_index=True)
        rep_idx_1based = (first_pos + 1).astype(np.int32)

    n_atoms = len(clu_abs0)
    n_types = int(rep_idx_1based.size)
    pos_sorted = clu_abs0.atoms.get_positions()[eq_order].astype(np.float64)
    z_sorted = clu_abs0.atoms.get_atomic_numbers()[eq_order].astype(np.int32)
    uj2_sorted = uj2_orig[perm_src][eq_order].astype(np.float64)
    mt_r_type, mt_s_type, mt_r_s, mt_s_s, fwd_s, bwd_s, ra_s = _extract_mt_type_arrays(
        cluster, perm_src, eq_order, rep_idx_1based
    )

    coords_f = np.asfortranarray(pos_sorted.T, dtype=np.float64)
    z_arr = np.ascontiguousarray(z_sorted, dtype=np.int32)
    grp_arr = np.ascontiguousarray(groupn_1based, dtype=np.int32)
    rep_arr = np.ascontiguousarray(rep_idx_1based, dtype=np.int32)
    ion_arr = np.zeros(101, dtype=np.float64)
    for sym, chg in config.muffin_tin.ionicity.items():
        z_sym = atomic_numbers.get(sym)
        if z_sym is not None and 0 <= z_sym <= 100:
            ion_arr[z_sym] = float(chg)

    nk_tot = 2 * lmaxt + 1
    lmax_type_arr = np.zeros(n_types, dtype=np.int32)
    tl_raw = np.zeros((nk_tot, n_types), dtype=np.complex128, order="F")
    rad_raw = np.zeros(2, dtype=np.complex128)
    irreg_raw = np.zeros(2, dtype=np.complex128)
    capi = get_capi()
    k_re, k_im = capi.ffi.new("double *"), capi.ffi.new("double *")
    vc_re, vc_im = capi.ffi.new("double *"), capi.ffi.new("double *")
    eftr_p = capi.ffi.new("double *")
    desc, _keep = pack_phagen_desc(
        capi,
        n_atoms=n_atoms,
        n_types=n_types,
        lmaxt=lmaxt,
        ihole=ihole,
        l0i=l0i,
        charelx_ex=charelx_ex,
        i_exc_pot=i_exc_pot,
        i_relc=0,
        lmax_mode=lmax_mode_code,
        use_nr_limit=1 if nr_limit else 0,
        e_kin_ry=ke_ry,
        gamma_ry=gamma_ry,
        ovlpfac=float(config.muffin_tin.radius_overlapping),
        hydrogen_radius_ang=float(config.muffin_tin.hydrogen_radius_ang),
        coords_f=coords_f,
        z_arr=z_arr,
        grp_arr=grp_arr,
        rep_arr=rep_arr,
        ion_arr=ion_arr,
        mt_radius_ang=mt_r_type,
        mt_radius_scale=mt_s_type,
    )
    ierr = int(
        capi.lib.msspec_phagen_compute_dirac(
            desc,
            capi.ffi.cast("int32_t *", lmax_type_arr.ctypes.data),
            k_re,
            k_im,
            capi.ffi.cast("double _Complex *", tl_raw.ctypes.data),
            capi.ffi.NULL,
            capi.ffi.cast("double _Complex *", rad_raw.ctypes.data),
            capi.ffi.cast("double _Complex *", irreg_raw.ctypes.data),
            capi.ffi.NULL,
            vc_re,
            vc_im,
            eftr_p,
        )
    )
    raise_for_capi_error("msspec_phagen_compute_dirac", ierr, capi)

    tl_kap_ms = np.asfortranarray(tl_raw, dtype=np.complex128)
    z_types = z_sorted[rep_idx_1based - 1]
    lmax_type_arr, tl_kap_ms, _ = _apply_tmatrix_truncation(
        lmax_type_arr, tl_kap_ms, z_types, config, l0i, is_dirac=True
    )
    dmat = DiracTMatrixData(
        k_wave=complex(float(k_re[0]), float(k_im[0])),
        lmax_type=lmax_type_arr,
        tl_kappa=tl_kap_ms,
        n_types=n_types,
        lmax_global=lmaxt,
        rad_minus=complex(rad_raw[0]),
        rad_plus=complex(rad_raw[1]),
        irreg_minus=complex(irreg_raw[0]),
        irreg_plus=complex(irreg_raw[1]),
    )
    clu_out = Cluster(
        atoms=Atoms(numbers=z_sorted, positions=pos_sorted),
        absorber=0,
        mt_radius=mt_r_s,
        mt_radius_scale=mt_s_s,
        mean_square_vibration=(None if cluster.mean_square_vibration is None else uj2_sorted),
        forward_angle=fwd_s,
        backward_angle=bwd_s,
        ra_cutoff=ra_s,
        site_labels=(
            tuple(cluster.site_labels[perm_src[int(i)]] for i in eq_order)
            if cluster.site_labels is not None
            else None
        ),
    )
    return clu_out, grp_arr, dmat


def solve_dirac_magnetic_tmatrix(
    r_mesh: NDArray[np.float64],
    v_pot_ry: NDArray[np.float64],
    b_xc_ry: NDArray[np.float64],
    e_kin_ry: float,
    lmax: int,
    *,
    z_nuc: int = 0,
    nr_limit: bool = False,
    theta_m_deg: float = 0.0,
    phi_m_deg: float = 0.0,
) -> NDArray[np.complex128]:
    """Solve coupled magnetic Dirac single-site T-matrix (raw unconjugated convention)."""
    r_arr = np.ascontiguousarray(r_mesh, dtype=np.float64)
    v_arr = np.ascontiguousarray(v_pot_ry, dtype=np.float64)
    b_arr = np.ascontiguousarray(b_xc_ry, dtype=np.float64)
    if r_arr.ndim != 1 or v_arr.shape != r_arr.shape or b_arr.shape != r_arr.shape:
        raise ValueError("r_mesh, v_pot_ry, and b_xc_ry must be 1D arrays of equal length")
    nch = 2 * (lmax + 1) * (lmax + 1)
    t_out = np.zeros((nch, nch), dtype=np.complex128, order="F")
    capi = get_capi()
    ierr = int(
        capi.lib.msspec_dirac_magnetic_tmatrix(
            int(r_arr.size),
            capi.ffi.cast("double *", r_arr.ctypes.data),
            capi.ffi.cast("double *", v_arr.ctypes.data),
            capi.ffi.cast("double *", b_arr.ctypes.data),
            float(e_kin_ry),
            int(lmax),
            int(z_nuc),
            1 if nr_limit else 0,
            float(np.deg2rad(theta_m_deg)),
            float(np.deg2rad(phi_m_deg)),
            capi.ffi.cast("double _Complex *", t_out.ctypes.data),
        )
    )
    if ierr != 0:
        raise RuntimeError(f"msspec_dirac_magnetic_tmatrix failed with ierr={ierr}")
    return np.ascontiguousarray(t_out)


def compute_lsda_bxc_profile(
    r_mesh: ArrayLike,
    rho_4pir2: ArrayLike,
    r_mt: float,
    mag_moment_mu_b: float,
) -> NDArray[np.float64]:
    """Compute radial LSDA exchange-correlation field ``B_xc(r)`` (Ry) from total density."""
    r_arr = np.ascontiguousarray(r_mesh, dtype=np.float64)
    rho_arr = np.ascontiguousarray(rho_4pir2, dtype=np.float64)
    if r_arr.ndim != 1 or rho_arr.shape != r_arr.shape or r_arr.size == 0:
        raise ValueError("r_mesh and rho_4pir2 must be non-empty 1D arrays of equal length")
    if r_mt <= 0.0:
        raise ValueError(f"r_mt must be > 0, got {r_mt}")
    b_out = np.zeros(r_arr.size, dtype=np.float64)
    capi = get_capi()
    ierr = int(
        capi.lib.msspec_lsda_bxc_profile(
            int(r_arr.size),
            capi.ffi.cast("double *", r_arr.ctypes.data),
            capi.ffi.cast("double *", rho_arr.ctypes.data),
            float(r_mt),
            float(mag_moment_mu_b),
            capi.ffi.cast("double *", b_out.ctypes.data),
        )
    )
    if ierr != 0:
        raise RuntimeError(f"msspec_lsda_bxc_profile failed with ierr={ierr}")
    return b_out


def compute_dirac_magnetic_potential_and_tmatrix(
    cluster: Cluster,
    config: PEDConfig,
    *,
    noproto: bool = True,
    lmaxt_override: int | None = None,
    nr_limit: bool = False,
) -> tuple[Cluster, NDArray[np.int32], DiracTMatrixData]:
    """Compute muffin-tin potential and magnetic Dirac T-matrix with optional non-collinear M."""
    validate_supported_options(cluster, config)
    _, l0i, _, xray_name = parse_level(config.level)
    ihole = _EDGE_TO_HOLE.get(xray_name.strip().lower())
    if ihole is None:
        raise ValueError(f"Unsupported core-hole edge: {xray_name!r}")

    ke_ry = float(config.kinetic_energy_ev) / RY_TO_EV
    gamma_ry = float(config.tmatrix.imaginary_part_ev) / RY_TO_EV
    lmaxt = (
        int(lmaxt_override)
        if lmaxt_override is not None
        else (int(config.tmatrix.lmaxt) if config.tmatrix.lmaxt is not None else 6)
    )
    if lmaxt_override is not None or config.tmatrix.lmax_mode == "imposed":
        lmax_mode_code = 0
    elif config.tmatrix.lmax_mode == "max_ke":
        lmax_mode_code = 1
    else:
        lmax_mode_code = 2
    i_exc_pot = _XC_CODE.get(config.tmatrix.exchange_correlation, 5)
    charelx_ex = 1 if config.muffin_tin.charge_relaxation else 0

    pos_orig = cluster.atoms.get_positions().astype(np.float64)
    z_orig = cluster.atoms.get_atomic_numbers().astype(np.int32)
    uj2_orig = (
        np.zeros(len(cluster), dtype=np.float64)
        if cluster.mean_square_vibration is None
        else np.asarray(cluster.mean_square_vibration, dtype=np.float64)
    )
    origin = pos_orig[cluster.absorber].copy()
    perm_src = [cluster.absorber] + [i for i in range(len(cluster)) if i != cluster.absorber]
    atoms_abs0 = Atoms(numbers=z_orig[perm_src], positions=pos_orig[perm_src] - origin)
    clu_abs0 = Cluster(atoms=atoms_abs0, absorber=0, mean_square_vibration=uj2_orig[perm_src])

    seq = seteqs_cluster(clu_abs0)
    if noproto:
        n_atoms = len(clu_abs0)
        eq_order = np.arange(n_atoms, dtype=np.int32)
        groupn_1based = np.arange(1, n_atoms + 1, dtype=np.int32)
        rep_idx_1based = np.arange(1, n_atoms + 1, dtype=np.int32)
    else:
        eq_order = seq.order.astype(np.int32)
        class_sorted = seq.class_ids[eq_order]
        groupn_1based = (class_sorted + 1).astype(np.int32)
        _, first_pos = np.unique(class_sorted, return_index=True)
        rep_idx_1based = (first_pos + 1).astype(np.int32)

    n_atoms = len(clu_abs0)
    n_types = int(rep_idx_1based.size)
    pos_sorted = clu_abs0.atoms.get_positions()[eq_order].astype(np.float64)
    z_sorted = clu_abs0.atoms.get_atomic_numbers()[eq_order].astype(np.int32)
    uj2_sorted = uj2_orig[perm_src][eq_order].astype(np.float64)
    mt_r_type, mt_s_type, mt_r_s, mt_s_s, fwd_s, bwd_s, ra_s = _extract_mt_type_arrays(
        cluster, perm_src, eq_order, rep_idx_1based
    )

    coords_f = np.asfortranarray(pos_sorted.T, dtype=np.float64)
    z_arr = np.ascontiguousarray(z_sorted, dtype=np.int32)
    grp_arr = np.ascontiguousarray(groupn_1based, dtype=np.int32)
    rep_arr = np.ascontiguousarray(rep_idx_1based, dtype=np.int32)
    ion_arr = np.zeros(101, dtype=np.float64)
    for sym, chg in config.muffin_tin.ionicity.items():
        z_sym = atomic_numbers.get(sym)
        if z_sym is not None and 0 <= z_sym <= 100:
            ion_arr[z_sym] = float(chg)

    use_radial_lsda = bool(config.muffin_tin.magnetic_moments_mu_b)
    b_xc_mode = 1 if use_radial_lsda else 0
    b_xc_type_ry = np.zeros(n_types, dtype=np.float64)
    from msspec._common import resolve_site_mag_direction_deg

    labels_orig = cluster.site_labels
    labels_sorted = (
        tuple(labels_orig[perm_src[int(i)]] for i in eq_order)
        if labels_orig is not None
        else tuple(chemical_symbols[int(zv)] for zv in z_sorted)
    )
    th_m_rad = np.zeros(n_types, dtype=np.float64)
    ph_m_rad = np.zeros(n_types, dtype=np.float64)
    for ityp in range(n_types):
        rep_pos = int(rep_idx_1based[ityp]) - 1
        rep_z = int(z_sorted[rep_pos])
        sym = chemical_symbols[rep_z]
        lbl = labels_sorted[rep_pos]
        th_d, ph_d = resolve_site_mag_direction_deg(config.muffin_tin.mag_direction_deg, lbl, sym)
        th_m_rad[ityp] = float(np.deg2rad(th_d))
        ph_m_rad[ityp] = float(np.deg2rad(ph_d))
        if use_radial_lsda:
            b_xc_type_ry[ityp] = float(
                config.muffin_tin.magnetic_moments_mu_b.get(
                    lbl, config.muffin_tin.magnetic_moments_mu_b.get(sym, 0.0)
                )
            )
        else:
            b_ev = float(
                config.muffin_tin.b_xc_ev.get(lbl, config.muffin_tin.b_xc_ev.get(sym, 0.0))
            )
            b_xc_type_ry[ityp] = b_ev / RY_TO_EV

    nk_tot = 2 * lmaxt + 1
    nch_max = 2 * (lmaxt + 1) * (lmaxt + 1)
    lmax_type_arr = np.zeros(n_types, dtype=np.int32)
    tl_raw = np.zeros((nk_tot, n_types), dtype=np.complex128, order="F")
    t_mag_raw = np.zeros((nch_max, nch_max, n_types), dtype=np.complex128, order="F")
    rad_raw = np.zeros(2, dtype=np.complex128)
    irreg_raw = np.zeros(2, dtype=np.complex128)
    irreg_mag_raw = np.zeros((nch_max, nch_max), dtype=np.complex128, order="F")

    capi = get_capi()
    k_re, k_im = capi.ffi.new("double *"), capi.ffi.new("double *")
    vc_re, vc_im = capi.ffi.new("double *"), capi.ffi.new("double *")
    eftr_p = capi.ffi.new("double *")
    desc, _keep = pack_phagen_desc(
        capi,
        n_atoms=n_atoms,
        n_types=n_types,
        lmaxt=lmaxt,
        ihole=ihole,
        l0i=l0i,
        charelx_ex=charelx_ex,
        i_exc_pot=i_exc_pot,
        i_relc=0,
        lmax_mode=lmax_mode_code,
        use_nr_limit=1 if nr_limit else 0,
        b_xc_mode=b_xc_mode,
        e_kin_ry=ke_ry,
        gamma_ry=gamma_ry,
        ovlpfac=float(config.muffin_tin.radius_overlapping),
        hydrogen_radius_ang=float(config.muffin_tin.hydrogen_radius_ang),
        coords_f=coords_f,
        z_arr=z_arr,
        grp_arr=grp_arr,
        rep_arr=rep_arr,
        ion_arr=ion_arr,
        b_xc_type_ry=b_xc_type_ry,
        theta_m_rad=th_m_rad,
        phi_m_rad=ph_m_rad,
        mt_radius_ang=mt_r_type,
        mt_radius_scale=mt_s_type,
    )
    ierr = int(
        capi.lib.msspec_phagen_compute_dirac(
            desc,
            capi.ffi.cast("int32_t *", lmax_type_arr.ctypes.data),
            k_re,
            k_im,
            capi.ffi.cast("double _Complex *", tl_raw.ctypes.data),
            capi.ffi.cast("double _Complex *", t_mag_raw.ctypes.data),
            capi.ffi.cast("double _Complex *", rad_raw.ctypes.data),
            capi.ffi.cast("double _Complex *", irreg_raw.ctypes.data),
            capi.ffi.cast("double _Complex *", irreg_mag_raw.ctypes.data),
            vc_re,
            vc_im,
            eftr_p,
        )
    )
    raise_for_capi_error("msspec_phagen_compute_dirac (magnetic)", ierr, capi)

    tl_kap_mag = np.asfortranarray(tl_raw, dtype=np.complex128)
    tmag_ms = np.asfortranarray(t_mag_raw, dtype=np.complex128)
    z_types = z_sorted[rep_idx_1based - 1]
    lmax_type_arr, tl_kap_mag, tmag_ms = _apply_tmatrix_truncation(
        lmax_type_arr, tl_kap_mag, z_types, config, l0i, is_dirac=True, t_mat_mag=tmag_ms
    )
    irreg_mag_ms = np.asfortranarray(irreg_mag_raw, dtype=np.complex128)
    n_abs_keep = 2 * (int(lmax_type_arr[0]) + 1) * (int(lmax_type_arr[0]) + 1)
    if n_abs_keep < nch_max:
        irreg_mag_ms[n_abs_keep:, :] = 0.0j
        irreg_mag_ms[:, n_abs_keep:] = 0.0j
    dmat = DiracTMatrixData(
        k_wave=complex(float(k_re[0]), float(k_im[0])),
        lmax_type=lmax_type_arr,
        tl_kappa=tl_kap_mag,
        n_types=n_types,
        lmax_global=lmaxt,
        rad_minus=complex(rad_raw[0]),
        rad_plus=complex(rad_raw[1]),
        irreg_minus=complex(irreg_raw[0]),
        irreg_plus=complex(irreg_raw[1]),
        t_mat_mag=tmag_ms,
        irreg_mag=irreg_mag_ms,
    )
    clu_out = Cluster(
        atoms=Atoms(numbers=z_sorted, positions=pos_sorted),
        absorber=0,
        mt_radius=mt_r_s,
        mt_radius_scale=mt_s_s,
        mean_square_vibration=(None if cluster.mean_square_vibration is None else uj2_sorted),
        forward_angle=fwd_s,
        backward_angle=bwd_s,
        ra_cutoff=ra_s,
        site_labels=(
            tuple(cluster.site_labels[perm_src[int(i)]] for i in eq_order)
            if cluster.site_labels is not None
            else None
        ),
    )
    return clu_out, grp_arr, dmat


def _destroy_mt_ctx(capi: Any, ctx_ptr: Any) -> None:
    if ctx_ptr is not None and ctx_ptr != capi.ffi.NULL:
        capi.lib.msspec_mt_context_destroy(ctx_ptr)


class PotentialCache:
    """Reusable two-stage muffin-tin potential cache (``mt_context_t``) across energies.

    Stage 1 builds the energy-independent atomic SCF, Mattheiss muffin-tin
    superposition, Norman radii, linear-log mesh, and absorber core wavefunction once.
    Stage 2 evaluates single-site scalar, Dirac, or magnetic Dirac scattering matrices
    at arbitrary kinetic energies (including native ``E_k <= 0`` for Dirac).
    """

    def __init__(
        self,
        cluster: Cluster,
        config: PEDConfig,
        *,
        noproto: bool = True,
        lmaxt_override: int | None = None,
    ) -> None:
        validate_supported_options(cluster, config)
        self._config = config
        self._lmaxt_override = lmaxt_override
        _, l0i, _, xray_name = parse_level(config.level)
        ihole = _EDGE_TO_HOLE.get(xray_name.strip().lower())
        if ihole is None:
            raise ValueError(f"Unsupported core-hole edge: {xray_name!r}")
        self._l0i = l0i
        self._ihole = ihole
        self._i_exc_pot = _XC_CODE.get(config.tmatrix.exchange_correlation, 5)
        self._charelx_ex = 1 if config.muffin_tin.charge_relaxation else 0

        pos_orig = cluster.atoms.get_positions().astype(np.float64)
        z_orig = cluster.atoms.get_atomic_numbers().astype(np.int32)
        uj2_orig = (
            np.zeros(len(cluster), dtype=np.float64)
            if cluster.mean_square_vibration is None
            else np.asarray(cluster.mean_square_vibration, dtype=np.float64)
        )
        origin = pos_orig[cluster.absorber].copy()
        perm_src = [cluster.absorber] + [i for i in range(len(cluster)) if i != cluster.absorber]
        atoms_abs0 = Atoms(numbers=z_orig[perm_src], positions=pos_orig[perm_src] - origin)
        clu_abs0 = Cluster(atoms=atoms_abs0, absorber=0, mean_square_vibration=uj2_orig[perm_src])

        seq = seteqs_cluster(clu_abs0)
        if noproto:
            n_atoms = len(clu_abs0)
            eq_order = np.arange(n_atoms, dtype=np.int32)
            groupn_1based = np.arange(1, n_atoms + 1, dtype=np.int32)
            rep_idx_1based = np.arange(1, n_atoms + 1, dtype=np.int32)
        else:
            eq_order = seq.order.astype(np.int32)
            class_sorted = seq.class_ids[eq_order]
            groupn_1based = (class_sorted + 1).astype(np.int32)
            _, first_pos = np.unique(class_sorted, return_index=True)
            rep_idx_1based = (first_pos + 1).astype(np.int32)

        n_atoms = len(clu_abs0)
        n_types = int(rep_idx_1based.size)
        pos_sorted = clu_abs0.atoms.get_positions()[eq_order].astype(np.float64)
        z_sorted = clu_abs0.atoms.get_atomic_numbers()[eq_order].astype(np.int32)
        uj2_sorted = uj2_orig[perm_src][eq_order].astype(np.float64)
        mt_r_type, mt_s_type, mt_r_s, mt_s_s, fwd_s, bwd_s, ra_s = _extract_mt_type_arrays(
            cluster, perm_src, eq_order, rep_idx_1based
        )

        coords_f = np.asfortranarray(pos_sorted.T, dtype=np.float64)
        z_arr = np.ascontiguousarray(z_sorted, dtype=np.int32)
        grp_arr = np.ascontiguousarray(groupn_1based, dtype=np.int32)
        rep_arr = np.ascontiguousarray(rep_idx_1based, dtype=np.int32)
        ion_arr = np.zeros(101, dtype=np.float64)
        for sym, chg in config.muffin_tin.ionicity.items():
            z_sym = atomic_numbers.get(sym)
            if z_sym is not None and 0 <= z_sym <= 100:
                ion_arr[z_sym] = float(chg)

        self._n_types = n_types
        self._z_types = z_sorted[rep_idx_1based - 1]
        self._labels_sorted = (
            tuple(cluster.site_labels[perm_src[int(i)]] for i in eq_order)
            if cluster.site_labels is not None
            else tuple(chemical_symbols[int(zv)] for zv in z_sorted)
        )
        self._rep_idx_1based = rep_idx_1based
        self.atom_types_1based = grp_arr
        self.cluster = Cluster(
            atoms=Atoms(numbers=z_sorted, positions=pos_sorted),
            absorber=0,
            mt_radius=mt_r_s,
            mt_radius_scale=mt_s_s,
            mean_square_vibration=(None if cluster.mean_square_vibration is None else uj2_sorted),
            forward_angle=fwd_s,
            backward_angle=bwd_s,
            ra_cutoff=ra_s,
            site_labels=(
                tuple(cluster.site_labels[perm_src[int(i)]] for i in eq_order)
                if cluster.site_labels is not None
                else None
            ),
        )

        self._capi = get_capi()
        desc, _keep = pack_phagen_desc(
            self._capi,
            n_atoms=n_atoms,
            n_types=n_types,
            lmaxt=1,
            ihole=ihole,
            l0i=l0i,
            charelx_ex=self._charelx_ex,
            i_exc_pot=self._i_exc_pot,
            i_relc=0,
            lmax_mode=0,
            e_kin_ry=1.0,
            gamma_ry=0.0,
            ovlpfac=float(config.muffin_tin.radius_overlapping),
            hydrogen_radius_ang=float(config.muffin_tin.hydrogen_radius_ang),
            coords_f=coords_f,
            z_arr=z_arr,
            grp_arr=grp_arr,
            rep_arr=rep_arr,
            ion_arr=ion_arr,
            mt_radius_ang=mt_r_type,
            mt_radius_scale=mt_s_type,
        )
        ctx_out = self._capi.ffi.new("void **")
        ierr = int(self._capi.lib.msspec_mt_context_create(desc, ctx_out))
        raise_for_capi_error("msspec_mt_context_create", ierr, self._capi)
        self._ctx_ptr = ctx_out[0]
        self._finalizer = weakref.finalize(self, _destroy_mt_ctx, self._capi, self._ctx_ptr)

    @property
    def closed(self) -> bool:
        return self._ctx_ptr is None

    def close(self) -> None:
        if self._ctx_ptr is not None:
            self._finalizer()
            self._ctx_ptr = None

    def __enter__(self) -> PotentialCache:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _resolve_lmax(self, default_lmax: int, lmaxt_override: int | None) -> tuple[int, int]:
        eff_override = self._lmaxt_override if lmaxt_override is None else lmaxt_override
        lmaxt = (
            int(eff_override)
            if eff_override is not None
            else (
                int(self._config.tmatrix.lmaxt)
                if self._config.tmatrix.lmaxt is not None
                else default_lmax
            )
        )
        if eff_override is not None or self._config.tmatrix.lmax_mode == "imposed":
            mode_code = 0
        elif self._config.tmatrix.lmax_mode == "max_ke":
            mode_code = 1
        else:
            mode_code = 2
        return lmaxt, mode_code

    def _ensure_open(self) -> Any:
        if self._ctx_ptr is None:
            raise RuntimeError("PotentialCache has already been closed")
        return self._ctx_ptr

    def eval_scalar(
        self,
        kinetic_energy_ev: float,
        *,
        lmaxt_override: int | None = None,
    ) -> PhagenBundle:
        """Evaluate scalar/scalar-relativistic scattering matrices at ``kinetic_energy_ev``."""
        ctx_ptr = self._ensure_open()
        lmaxt, mode_code = self._resolve_lmax(19, lmaxt_override)
        i_relc = 1 if self._config.muffin_tin.relativistic_mode == "scalar_relativistic" else 0
        ke_ry = float(kinetic_energy_ev) / RY_TO_EV
        gamma_ry = float(self._config.tmatrix.imaginary_part_ev) / RY_TO_EV

        lmax_type_arr = np.zeros(self._n_types, dtype=np.int32)
        tl_raw = np.zeros((lmaxt + 1, self._n_types), dtype=np.complex128, order="F")
        rad_raw = np.zeros(5, dtype=np.complex128)
        irreg_raw = np.zeros(2, dtype=np.complex128)
        ffi = self._capi.ffi
        k_re, k_im = ffi.new("double *"), ffi.new("double *")
        vc_re, vc_im = ffi.new("double *"), ffi.new("double *")
        eftr_p = ffi.new("double *")
        ierr = int(
            self._capi.lib.msspec_mt_context_eval_scalar(
                ctx_ptr,
                lmaxt,
                i_relc,
                mode_code,
                ke_ry,
                gamma_ry,
                ffi.cast("int32_t *", lmax_type_arr.ctypes.data),
                k_re,
                k_im,
                ffi.cast("double _Complex *", tl_raw.ctypes.data),
                ffi.cast("double _Complex *", rad_raw.ctypes.data),
                ffi.cast("double _Complex *", irreg_raw.ctypes.data),
                vc_re,
                vc_im,
                eftr_p,
            )
        )
        raise_for_capi_error("msspec_mt_context_eval_scalar", ierr, self._capi)
        lmax_type_arr, tl_ms, _ = _apply_tmatrix_truncation(
            lmax_type_arr, tl_raw, self._z_types, self._config, self._l0i, is_dirac=False
        )
        tmat = TMatrixData(
            k_wave=complex(float(k_re[0]), float(k_im[0])),
            lmax_type=lmax_type_arr,
            tl=np.asfortranarray(tl_ms, dtype=np.complex128),
            n_types=self._n_types,
            lmax_global=lmaxt,
        )
        rad = RadialData(
            regular=rad_raw.astype(np.complex128, copy=True),
            irreg_minus=complex(irreg_raw[0]),
            irreg_plus=complex(irreg_raw[1]),
        )
        return PhagenBundle(
            cluster=self.cluster,
            atom_types_1based=self.atom_types_1based,
            tmatrix=tmat,
            radial=rad,
            vcon_ry=complex(float(vc_re[0]), float(vc_im[0])),
            eftr_ry=float(eftr_p[0]),
        )

    def eval_dirac(
        self,
        kinetic_energy_ev: float,
        *,
        lmaxt_override: int | None = None,
        nr_limit: bool = False,
        magnetic: bool | None = None,
    ) -> tuple[Cluster, NDArray[np.int32], DiracTMatrixData]:
        """Evaluate Dirac (non-magnetic or magnetic) scattering at ``kinetic_energy_ev``.

        Supports native below-vacuum energies (``kinetic_energy_ev <= 0``) when
        ``|E - v_con| > 1e-12``.
        """
        ctx_ptr = self._ensure_open()
        use_mag = (
            bool(self._config.muffin_tin.b_xc_ev or self._config.muffin_tin.magnetic_moments_mu_b)
            if magnetic is None
            else magnetic
        )
        lmaxt, mode_code = self._resolve_lmax(6 if use_mag else 11, lmaxt_override)
        ke_ry = float(kinetic_energy_ev) / RY_TO_EV
        gamma_ry = float(self._config.tmatrix.imaginary_part_ev) / RY_TO_EV
        nk_tot = 2 * lmaxt + 1
        nch_max = 2 * (lmaxt + 1) * (lmaxt + 1)

        lmax_type_arr = np.zeros(self._n_types, dtype=np.int32)
        tl_raw = np.zeros((nk_tot, self._n_types), dtype=np.complex128, order="F")
        rad_raw = np.zeros(2, dtype=np.complex128)
        irreg_raw = np.zeros(2, dtype=np.complex128)
        ffi = self._capi.ffi
        k_re, k_im = ffi.new("double *"), ffi.new("double *")
        vc_re, vc_im = ffi.new("double *"), ffi.new("double *")
        eftr_p = ffi.new("double *")

        b_xc_ptr = ffi.NULL
        thm_ptr = ffi.NULL
        phm_ptr = ffi.NULL
        tmag_ptr = ffi.NULL
        imag_ptr = ffi.NULL
        b_xc_mode = 0
        t_mag_raw: NDArray[np.complex128] | None = None
        irreg_mag_raw: NDArray[np.complex128] | None = None
        _keep: tuple[Any, ...] = ()

        if use_mag:
            from msspec._common import resolve_site_mag_direction_deg

            use_radial_lsda = bool(self._config.muffin_tin.magnetic_moments_mu_b)
            b_xc_mode = 1 if use_radial_lsda else 0
            b_xc_arr = np.zeros(self._n_types, dtype=np.float64)
            th_m_rad = np.zeros(self._n_types, dtype=np.float64)
            ph_m_rad = np.zeros(self._n_types, dtype=np.float64)
            for ityp in range(self._n_types):
                rep_pos = int(self._rep_idx_1based[ityp]) - 1
                rep_z = int(self._z_types[ityp])
                sym = chemical_symbols[rep_z]
                lbl = self._labels_sorted[rep_pos]
                th_d, ph_d = resolve_site_mag_direction_deg(
                    self._config.muffin_tin.mag_direction_deg, lbl, sym
                )
                th_m_rad[ityp] = float(np.deg2rad(th_d))
                ph_m_rad[ityp] = float(np.deg2rad(ph_d))
                if use_radial_lsda:
                    b_xc_arr[ityp] = float(
                        self._config.muffin_tin.magnetic_moments_mu_b.get(
                            lbl, self._config.muffin_tin.magnetic_moments_mu_b.get(sym, 0.0)
                        )
                    )
                else:
                    b_ev = float(
                        self._config.muffin_tin.b_xc_ev.get(
                            lbl, self._config.muffin_tin.b_xc_ev.get(sym, 0.0)
                        )
                    )
                    b_xc_arr[ityp] = b_ev / RY_TO_EV
            t_mag_raw = np.zeros((nch_max, nch_max, self._n_types), dtype=np.complex128, order="F")
            irreg_mag_raw = np.zeros((nch_max, nch_max), dtype=np.complex128, order="F")
            b_xc_ptr = ffi.cast("double *", b_xc_arr.ctypes.data)
            thm_ptr = ffi.cast("double *", th_m_rad.ctypes.data)
            phm_ptr = ffi.cast("double *", ph_m_rad.ctypes.data)
            tmag_ptr = ffi.cast("double _Complex *", t_mag_raw.ctypes.data)
            imag_ptr = ffi.cast("double _Complex *", irreg_mag_raw.ctypes.data)
            _keep = (b_xc_arr, th_m_rad, ph_m_rad, t_mag_raw, irreg_mag_raw)

        ierr = int(
            self._capi.lib.msspec_mt_context_eval_dirac(
                ctx_ptr,
                lmaxt,
                mode_code,
                1 if nr_limit else 0,
                ke_ry,
                gamma_ry,
                b_xc_ptr,
                b_xc_mode,
                thm_ptr,
                phm_ptr,
                ffi.cast("int32_t *", lmax_type_arr.ctypes.data),
                k_re,
                k_im,
                ffi.cast("double _Complex *", tl_raw.ctypes.data),
                tmag_ptr,
                ffi.cast("double _Complex *", rad_raw.ctypes.data),
                ffi.NULL if use_mag else ffi.cast("double _Complex *", irreg_raw.ctypes.data),
                imag_ptr,
                vc_re,
                vc_im,
                eftr_p,
            )
        )
        _ = _keep
        raise_for_capi_error("msspec_mt_context_eval_dirac", ierr, self._capi)

        lmax_type_arr, tl_ms, t_mag_ms = _apply_tmatrix_truncation(
            lmax_type_arr,
            tl_raw,
            self._z_types,
            self._config,
            self._l0i,
            is_dirac=True,
            t_mat_mag=t_mag_raw,
        )
        if use_mag and irreg_mag_raw is not None:
            n_abs_keep = 2 * (int(lmax_type_arr[0]) + 1) * (int(lmax_type_arr[0]) + 1)
            if n_abs_keep < nch_max:
                irreg_mag_raw[n_abs_keep:, :] = 0.0j
                irreg_mag_raw[:, n_abs_keep:] = 0.0j
        dmat = DiracTMatrixData(
            k_wave=complex(float(k_re[0]), float(k_im[0])),
            lmax_type=lmax_type_arr,
            tl_kappa=np.asfortranarray(tl_ms, dtype=np.complex128),
            n_types=self._n_types,
            lmax_global=lmaxt,
            rad_minus=complex(rad_raw[0]),
            rad_plus=complex(rad_raw[1]),
            irreg_minus=0.0j if use_mag else complex(irreg_raw[0]),
            irreg_plus=0.0j if use_mag else complex(irreg_raw[1]),
            t_mat_mag=(
                None if t_mag_ms is None else np.asfortranarray(t_mag_ms, dtype=np.complex128)
            ),
            irreg_mag=irreg_mag_raw,
        )
        return self.cluster, self.atom_types_1based, dmat

    def eval_dirac_rad_rel(
        self,
        kinetic_energy_ev: float,
        *,
        lmaxt_override: int | None = None,
        nr_limit: bool = False,
    ) -> NDArray[np.complex128]:
        """Compute 4-slot ``kappa_f``-resolved relativistic ``(P_c, Q_c)`` dipole radials.

        Slot order: ``(l=li-1, -l-1), (l=li-1, +l), (l=li+1, -l-1), (l=li+1, +l)``.
        Returned directly in MsSpec propagator convention.
        """
        ctx_ptr = self._ensure_open()
        lmaxt, mode_code = self._resolve_lmax(11, lmaxt_override)
        ke_ry = float(kinetic_energy_ev) / RY_TO_EV
        gamma_ry = float(self._config.tmatrix.imaginary_part_ev) / RY_TO_EV
        rad_rel = np.zeros(4, dtype=np.complex128)
        ierr = int(
            self._capi.lib.msspec_mt_context_eval_dirac_rad_rel(
                ctx_ptr,
                lmaxt,
                mode_code,
                1 if nr_limit else 0,
                ke_ry,
                gamma_ry,
                self._capi.ffi.cast("double _Complex *", rad_rel.ctypes.data),
            )
        )
        raise_for_capi_error("msspec_mt_context_eval_dirac_rad_rel", ierr, self._capi)
        return rad_rel
