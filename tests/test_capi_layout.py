"""C/Fortran ABI v17 struct layout parity and thread-local msspec_last_error tests."""

from __future__ import annotations

import numpy as np

from msspec._capi import (
    EXPECTED_ABI_VERSION,
    get_capi,
    get_last_error,
    pack_cluster_desc,
    pack_eig_desc,
    pack_tmatrix_desc,
)


def test_abi_v17_struct_sizes_match_fortran() -> None:
    """All 7 bind(C) descriptor struct sizes match C/cffi byte-for-byte."""
    capi = get_capi()
    assert EXPECTED_ABI_VERSION == 17
    assert int(capi.lib.msspec_abi_version()) == 17

    fort_sizes = capi.ffi.new("int32_t[7]")
    ierr = int(capi.lib.msspec_capi_struct_sizes(fort_sizes))
    assert ierr == 0

    c_names = [
        "msspec_cluster_desc_t",
        "msspec_tmatrix_desc_t",
        "msspec_solver_desc_t",
        "msspec_ped_desc_t",
        "msspec_phagen_desc_t",
        "msspec_ext_pot_desc_t",
        "msspec_eig_desc_t",
    ]
    for idx, name in enumerate(c_names):
        c_sz = int(capi.ffi.sizeof(name))
        f_sz = int(fort_sizes[idx])
        assert c_sz == f_sz, f"Size mismatch for {name}: C={c_sz}, Fortran={f_sz}"
        assert c_sz % 8 == 0, f"{name} size {c_sz} is not 8-byte aligned"


def test_struct_size_validation_and_last_error_lifecycle() -> None:
    """Bad struct_size returns ierr=1 with message; valid call clears last error."""
    capi = get_capi()
    coords = np.asfortranarray(np.array([[0.0, 2.5], [0.0, 0.0], [0.0, 0.0]], dtype=np.float64))
    atypes = np.array([1, 1], dtype=np.int32)
    lmax_t = np.array([1], dtype=np.int32)
    tl = np.asfortranarray(np.array([[0.1 + 0.05j], [0.02 + 0.01j]], dtype=np.complex128))

    clu_d, clu_k = pack_cluster_desc(capi, 2, 1, 0.0, coords, atypes)
    tmat_d, tmat_k = pack_tmatrix_desc(capi, 1, 1, 0, 2.0 + 0.1j, lmax_t, tl)
    eig_bad = pack_eig_desc(capi, method=0, max_iter=20, tol=1e-8)
    eig_bad.struct_size = 4

    rho = capi.ffi.new("double *")
    n_iter = capi.ffi.new("int32_t *")
    ierr = int(capi.lib.msspec_eig_spectral_radius(clu_d, tmat_d, eig_bad, rho, n_iter))
    assert ierr == 1
    code, msg = get_last_error(capi)
    assert code == 1
    assert "struct_size" in msg

    eig_ok = pack_eig_desc(capi, method=0, max_iter=50, tol=1e-8)
    ierr = int(capi.lib.msspec_eig_spectral_radius(clu_d, tmat_d, eig_ok, rho, n_iter))
    _ = (clu_k, tmat_k)
    assert ierr == 0
    code, msg = get_last_error(capi)
    assert code == 0
    assert msg == ""
