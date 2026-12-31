"""High-level spectral-radius eigenvalue entry point backed by libmsspec_spec."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from msspec._capi import get_capi
from msspec.cluster import Cluster
from msspec.config import EIGConfig, ParityMode
from msspec.phagen_bridge import TMatrixData
from msspec.results import EIGResult


def run_eig(
    cluster: Cluster,
    atom_types_1based: NDArray[np.int32],
    tmatrix: TMatrixData,
    config: EIGConfig | None = None,
    *,
    parity_mode: ParityMode = ParityMode.CODATA,
    energy_ev: float | None = None,
) -> EIGResult:
    """Compute the spectral radius ``rho(T * G)`` using power iteration."""
    cfg = EIGConfig() if config is None else config
    if cfg.method != "power":
        raise NotImplementedError(
            f"EIG method {cfg.method!r} is not implemented; only 'power' is supported"
        )
    coords_f = np.asfortranarray(cluster.atoms.get_positions().T, dtype=np.float64)
    atypes = np.ascontiguousarray(atom_types_1based, dtype=np.int32)
    tl_f = np.asfortranarray(tmatrix.tl, dtype=np.complex128)
    lmax_t = np.ascontiguousarray(tmatrix.lmax_type, dtype=np.int32)

    capi = get_capi()
    rho_out = capi.ffi.new("double *")
    n_iter_out = capi.ffi.new("int32_t *")
    legacy_flag = 1 if parity_mode == ParityMode.LEGACY_COMPAT else 0

    ierr = int(
        capi.lib.msspec_eig_spectral_radius(
            len(cluster),
            cluster.absorber + 1,
            capi.ffi.cast("double *", coords_f.ctypes.data),
            capi.ffi.cast("int32_t *", atypes.ctypes.data),
            tmatrix.n_types,
            tmatrix.lmax_global,
            capi.ffi.cast("int32_t *", lmax_t.ctypes.data),
            float(tmatrix.k_wave.real),
            float(tmatrix.k_wave.imag),
            capi.ffi.cast("double _Complex *", tl_f.ctypes.data),
            legacy_flag,
            int(cfg.max_iter),
            float(cfg.tol),
            rho_out,
            n_iter_out,
        )
    )
    if ierr != 0:
        raise RuntimeError(f"msspec_eig_spectral_radius failed with ierr={ierr}")

    n_iter = int(n_iter_out[0])
    return EIGResult(
        spectral_radius=float(rho_out[0]),
        n_iter=n_iter,
        converged=n_iter < cfg.max_iter,
        energy_ev=energy_ev,
    )
