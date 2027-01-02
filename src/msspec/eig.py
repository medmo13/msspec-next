"""High-level spectral-radius eigenvalue entry point backed by libmsspec_spec."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from msspec._capi import (
    get_capi,
    pack_cluster_desc,
    pack_eig_desc,
    pack_tmatrix_desc,
    raise_for_capi_error,
)
from msspec.cluster import Cluster
from msspec.config import EIGConfig, ParityMode
from msspec.phagen_bridge import TMatrixData
from msspec.results import EIGResult

_EIG_METHOD_CODE = {"power": 0, "arnoldi": 1, "inversion": 2}


def run_eig(
    cluster: Cluster,
    atom_types_1based: NDArray[np.int32],
    tmatrix: TMatrixData,
    config: EIGConfig | None = None,
    *,
    parity_mode: ParityMode = ParityMode.CODATA,
    energy_ev: float | None = None,
) -> EIGResult:
    """Compute the spectral radius ``rho(T * G)`` using power, Arnoldi, or dense zgeev."""
    cfg = EIGConfig() if config is None else config
    if cfg.method not in _EIG_METHOD_CODE:
        raise ValueError(
            f"Unsupported EIG method {cfg.method!r}; expected 'power', 'arnoldi', or 'inversion'"
        )
    coords_f = np.asfortranarray(cluster.atoms.get_positions().T, dtype=np.float64)
    atypes = np.ascontiguousarray(atom_types_1based, dtype=np.int32)
    tl_f = np.asfortranarray(tmatrix.tl, dtype=np.complex128)
    lmax_t = np.ascontiguousarray(tmatrix.lmax_type, dtype=np.int32)

    capi = get_capi()
    clu_desc, clu_keep = pack_cluster_desc(
        capi,
        n_atoms=len(cluster),
        absorber_idx_1based=cluster.absorber + 1,
        z_surf=float(np.max(coords_f[2, :])),
        coords_f=coords_f,
        atypes_1based=atypes,
    )
    tmat_desc, tmat_keep = pack_tmatrix_desc(
        capi,
        n_types=tmatrix.n_types,
        lmax_global=tmatrix.lmax_global,
        ipotc=0,
        k_wave=tmatrix.k_wave,
        lmax_type=lmax_t,
        tl_flat=tl_f,
    )
    eig_desc = pack_eig_desc(
        capi,
        method=_EIG_METHOD_CODE[cfg.method],
        max_iter=int(cfg.max_iter),
        block_size=6,
        legacy_compat=1 if parity_mode == ParityMode.LEGACY_COMPAT else 0,
        tol=float(cfg.tol),
    )
    rho_out = capi.ffi.new("double *")
    n_iter_out = capi.ffi.new("int32_t *")

    ierr = int(
        capi.lib.msspec_eig_spectral_radius(clu_desc, tmat_desc, eig_desc, rho_out, n_iter_out)
    )
    _ = (clu_keep, tmat_keep)
    raise_for_capi_error("msspec_eig_spectral_radius", ierr, capi)

    n_iter = int(n_iter_out[0])
    return EIGResult(
        spectral_radius=float(rho_out[0]),
        n_iter=n_iter,
        converged=n_iter < cfg.max_iter,
        energy_ev=energy_ev,
    )
