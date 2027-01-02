"""Dirac and magnetic-Dirac single-site scattering wrappers."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols
from numpy.typing import ArrayLike, NDArray

from msspec._capi import (
    get_capi,
    pack_phagen_desc,
    raise_for_capi_error,
)
from msspec._phagen_common import (
    _EDGE_TO_HOLE,
    _XC_CODE,
    RY_TO_EV,
    _apply_tmatrix_truncation,
    _extract_mt_type_arrays,
)
from msspec.cluster import Cluster, seteqs_cluster
from msspec.config import PEDConfig, validate_supported_options
from msspec.data import parse_level
from msspec.phagen_bridge import DiracTMatrixData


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
