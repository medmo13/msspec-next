"""Pure Fortran 2008+ in-memory phagen wrappers and PotentialCache."""

from __future__ import annotations

import weakref
from typing import Any

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols
from numpy.typing import NDArray

from msspec._capi import get_capi, pack_phagen_desc, raise_for_capi_error
from msspec._phagen_common import (
    _EDGE_TO_HOLE as _EDGE_TO_HOLE,
)
from msspec._phagen_common import (
    _LMAX_MODE_MAP as _LMAX_MODE_MAP,
)
from msspec._phagen_common import (
    _XC_CODE as _XC_CODE,
)
from msspec._phagen_common import (
    _XC_MAP as _XC_MAP,
)
from msspec._phagen_common import (
    RY_TO_EV as RY_TO_EV,
)
from msspec._phagen_common import (
    PhagenBundle as PhagenBundle,
)
from msspec._phagen_common import (
    _apply_tmatrix_truncation as _apply_tmatrix_truncation,
)
from msspec._phagen_common import (
    _extract_mt_type_arrays as _extract_mt_type_arrays,
)
from msspec._phagen_common import (
    compute_potential_and_tmatrix as compute_potential_and_tmatrix,
)
from msspec._phagen_common import (
    solve_radial_phase_shifts as solve_radial_phase_shifts,
)
from msspec._phagen_common import (
    write_phagen_input as write_phagen_input,
)
from msspec._phagen_dirac import (
    build_cg_matrix as build_cg_matrix,
)
from msspec._phagen_dirac import (
    compute_dirac_magnetic_potential_and_tmatrix as compute_dirac_magnetic_potential_and_tmatrix,
)
from msspec._phagen_dirac import (
    compute_dirac_potential_and_tmatrix as compute_dirac_potential_and_tmatrix,
)
from msspec._phagen_dirac import (
    compute_lsda_bxc_profile as compute_lsda_bxc_profile,
)
from msspec._phagen_dirac import (
    solve_dirac_magnetic_tmatrix as solve_dirac_magnetic_tmatrix,
)
from msspec._phagen_dirac import (
    solve_dirac_phase_shifts as solve_dirac_phase_shifts,
)
from msspec.cluster import Cluster, seteqs_cluster
from msspec.config import PEDConfig, validate_supported_options
from msspec.data import parse_level
from msspec.phagen_bridge import DiracTMatrixData, RadialData, TMatrixData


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
