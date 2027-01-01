"""Low-level cffi ABI bindings to libmsspec_spec (ABI v17)."""

from __future__ import annotations

import os
import re
import sysconfig
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from cffi import FFI
from threadpoolctl import threadpool_limits

EXPECTED_ABI_VERSION = 17


def _library_filename() -> str:
    if os.name == "nt":
        return "msspec_spec.dll"
    if os.uname().sysname == "Darwin":
        return "libmsspec_spec.dylib"
    return "libmsspec_spec.so"


def find_library_path() -> Path:
    """Locate the compiled ``libmsspec_spec`` shared library.

    Supports ``MSSPEC_LIB_PATH`` override (e.g. for strict debug builds), wheel
    installs (``msspec/_libs`` beside ``__init__.py``), and ``scikit-build-core``
    redirect editable installs (installed in ``platlib``).
    """
    env_override = os.environ.get("MSSPEC_LIB_PATH")
    if env_override:
        return Path(env_override).expanduser().resolve()
    filename = _library_filename()
    candidates = [
        Path(__file__).resolve().parent / "_libs" / filename,
        Path(sysconfig.get_path("platlib")) / "msspec" / "_libs" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def _clean_c_header(raw_header: str) -> str:
    """Strip preprocessor directives that cffi.cdef does not parse directly."""
    lines: list[str] = []
    for line in raw_header.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if stripped in ('extern "C" {', "}"):
            continue
        lines.append(line)
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


class _CAPI:
    def __init__(self) -> None:
        lib_path = find_library_path()
        header_path = lib_path.parent / "msspec_capi.h"
        if not header_path.exists():
            alt = Path(__file__).resolve().parents[2] / "include" / "msspec_capi.h"
            if alt.exists():
                header_path = alt
        if not header_path.exists():
            raise FileNotFoundError(f"Missing C API header: {header_path}")
        if not lib_path.exists():
            raise FileNotFoundError(
                f"Missing compiled Fortran library: {lib_path}. "
                "Install with `uv pip install -e .` or build via CMake."
            )

        self.ffi = FFI()
        self.ffi.cdef(_clean_c_header(header_path.read_text(encoding="utf-8")))
        self.lib: Any = self.ffi.dlopen(str(lib_path))
        abi_ver = int(self.lib.msspec_abi_version())
        if abi_ver != EXPECTED_ABI_VERSION:
            raise RuntimeError(
                f"ABI mismatch: expected {EXPECTED_ABI_VERSION}, got {abi_ver} from {lib_path}"
            )


_INSTANCE: _CAPI | None = None


def get_capi() -> _CAPI:
    """Return the lazily loaded cffi ABI handle for libmsspec_spec."""
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = _CAPI()
    return _INSTANCE


def get_last_error(capi: _CAPI | None = None) -> tuple[int, str]:
    """Return thread-local ``(error_code, message)`` from ``libmsspec_spec``."""
    handle = get_capi() if capi is None else capi
    buf = handle.ffi.new("char[256]")
    code = int(handle.lib.msspec_last_error(buf, 256))
    raw = handle.ffi.string(buf)
    msg = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    return code, msg


def raise_for_capi_error(func_name: str, ierr: int, capi: _CAPI | None = None) -> None:
    """Raise ``RuntimeError`` enriched with thread-local ``msspec_last_error``."""
    if ierr == 0:
        return
    _, detail = get_last_error(capi)
    if detail:
        raise RuntimeError(f"{func_name} failed with ierr={ierr}: {detail}")
    raise RuntimeError(f"{func_name} failed with ierr={ierr}")


def set_num_threads(n_threads: int) -> int:
    """Set the OpenMP thread count for ``libmsspec_spec`` and return the active count."""
    if n_threads < 0:
        raise ValueError("n_threads must be >= 0")
    capi = get_capi()
    return int(capi.lib.msspec_set_num_threads(int(n_threads)))


@contextmanager
def single_thread_blas() -> Iterator[None]:
    """Limit BLAS thread pools to 1 thread without restricting OpenMP threads."""
    with threadpool_limits(limits=1, user_api="blas"):
        yield


def pack_cluster_desc(
    capi: _CAPI,
    n_atoms: int,
    absorber_idx_1based: int,
    z_surf: float,
    coords_f: Any,
    atypes_1based: Any,
    uj2: Any | None = None,
    *,
    cos_fwd: Any | None = None,
    cos_bwd: Any | None = None,
    ra_cutoff_atom: Any | None = None,
) -> tuple[Any, tuple[Any, ...]]:
    """Allocate a ``msspec_cluster_desc_t`` with keepalive tuple for referenced buffers."""
    ffi = capi.ffi
    uj2_ptr = ffi.NULL if uj2 is None else ffi.cast("double *", uj2.ctypes.data)
    cfwd_ptr = ffi.NULL if cos_fwd is None else ffi.cast("double *", cos_fwd.ctypes.data)
    cbwd_ptr = ffi.NULL if cos_bwd is None else ffi.cast("double *", cos_bwd.ctypes.data)
    ra_ptr = (
        ffi.NULL if ra_cutoff_atom is None else ffi.cast("int32_t *", ra_cutoff_atom.ctypes.data)
    )
    desc = ffi.new(
        "msspec_cluster_desc_t *",
        {
            "struct_size": int(ffi.sizeof("msspec_cluster_desc_t")),
            "n_atoms": int(n_atoms),
            "absorber_idx": int(absorber_idx_1based),
            "pad_": 0,
            "z_surf": float(z_surf),
            "coords": ffi.cast("double *", coords_f.ctypes.data),
            "atom_type": ffi.cast("int32_t *", atypes_1based.ctypes.data),
            "uj2": uj2_ptr,
            "cos_fwd": cfwd_ptr,
            "cos_bwd": cbwd_ptr,
            "ra_cutoff_atom": ra_ptr,
        },
    )
    keepalive = (coords_f, atypes_1based, uj2, cos_fwd, cos_bwd, ra_cutoff_atom)
    return desc, keepalive


def pack_tmatrix_desc(
    capi: _CAPI,
    n_types: int,
    lmax_global: int,
    ipotc: int,
    k_wave: complex,
    lmax_type: Any,
    tl_flat: Any,
    *,
    is_magnetic: bool = False,
) -> tuple[Any, tuple[Any, ...]]:
    """Allocate a ``msspec_tmatrix_desc_t`` with keepalive tuple for referenced buffers."""
    ffi = capi.ffi
    desc = ffi.new(
        "msspec_tmatrix_desc_t *",
        {
            "struct_size": int(ffi.sizeof("msspec_tmatrix_desc_t")),
            "n_types": int(n_types),
            "lmax_global": int(lmax_global),
            "ipotc": int(ipotc),
            "is_magnetic": 1 if is_magnetic else 0,
            "pad_": 0,
            "k_re": float(k_wave.real),
            "k_im": float(k_wave.imag),
            "lmax_type": ffi.cast("int32_t *", lmax_type.ctypes.data),
            "tl_flat": ffi.cast("double _Complex *", tl_flat.ctypes.data),
        },
    )
    return desc, (lmax_type, tl_flat)


def pack_solver_desc(
    capi: _CAPI,
    *,
    algorithm: int,
    n_scat: int = 3,
    i_ren: int = 0,
    n_ren: int = 1,
    ce_ngr: int = 2,
    ra_cutoff: int = 0,
    ra_cutoff_damping: float = 0.0,
    gmres_restart: int = 30,
    imfp: int = 2,
    legacy_compat: int = 0,
    idwsph: int = 0,
    iatts: int = 1,
    num_threads: int = 0,
    ren_omega: complex = 1.0 + 0.0j,
    gmres_tol: float = 1e-10,
    xmfp0: float = 15.0,
) -> Any:
    """Allocate a ``msspec_solver_desc_t`` descriptor."""
    ffi = capi.ffi
    return ffi.new(
        "msspec_solver_desc_t *",
        {
            "struct_size": int(ffi.sizeof("msspec_solver_desc_t")),
            "algorithm": int(algorithm),
            "n_scat": int(n_scat),
            "i_ren": int(i_ren),
            "n_ren": int(n_ren),
            "ce_ngr": int(ce_ngr),
            "ra_cutoff": int(ra_cutoff),
            "gmres_restart": int(gmres_restart),
            "imfp": int(imfp),
            "legacy_compat": int(legacy_compat),
            "idwsph": int(idwsph),
            "iatts": int(iatts),
            "num_threads": int(num_threads),
            "pad_": 0,
            "ren_omega_re": float(ren_omega.real),
            "ren_omega_im": float(ren_omega.imag),
            "gmres_tol": float(gmres_tol),
            "xmfp0": float(xmfp0),
            "ra_cutoff_damping": float(ra_cutoff_damping),
        },
    )


def pack_ped_desc(
    capi: _CAPI,
    *,
    li: int,
    lf1: int,
    lf2: int,
    istep_lf: int,
    e_kin: float,
    e_photon: float,
    v_int: float,
    rad_minus: complex = 0.0j,
    rad_plus: complex = 0.0j,
    irreg_minus: complex = 0.0j,
    irreg_plus: complex = 0.0j,
    irreg_mag: Any | None = None,
    rad_rel: Any | None = None,
    flags: int = 0,
    kappa_i_sel: int = 0,
    ipol: int = 0,
    imod: int = 1,
    scan_is_theta: int = 1,
    th_lum_deg: float = -55.0,
    ph_lum_deg: float = 0.0,
    th0_deg: float = 0.0,
    ph0_deg: float = 0.0,
) -> Any:
    """Allocate a ``msspec_ped_desc_t`` descriptor."""
    ffi = capi.ffi
    irreg_mag_nch = 0 if irreg_mag is None else int(irreg_mag.shape[0])
    irreg_mag_ptr = (
        ffi.NULL if irreg_mag is None else ffi.cast("double _Complex *", irreg_mag.ctypes.data)
    )
    rad_rel_len = 0 if rad_rel is None else int(rad_rel.size)
    rad_rel_ptr = (
        ffi.NULL if rad_rel is None else ffi.cast("double _Complex *", rad_rel.ctypes.data)
    )
    return ffi.new(
        "msspec_ped_desc_t *",
        {
            "struct_size": int(ffi.sizeof("msspec_ped_desc_t")),
            "li": int(li),
            "lf1": int(lf1),
            "lf2": int(lf2),
            "istep_lf": int(istep_lf),
            "kappa_i_sel": int(kappa_i_sel),
            "ipol": int(ipol),
            "imod": int(imod),
            "scan_is_theta": int(scan_is_theta),
            "pad_head_": 0,
            "e_kin": float(e_kin),
            "e_photon": float(e_photon),
            "v_int": float(v_int),
            "th_lum_deg": float(th_lum_deg),
            "ph_lum_deg": float(ph_lum_deg),
            "th0_deg": float(th0_deg),
            "ph0_deg": float(ph0_deg),
            "rad_minus_re": float(rad_minus.real),
            "rad_minus_im": float(rad_minus.imag),
            "rad_plus_re": float(rad_plus.real),
            "rad_plus_im": float(rad_plus.imag),
            "irreg_minus_re": float(irreg_minus.real),
            "irreg_minus_im": float(irreg_minus.imag),
            "irreg_plus_re": float(irreg_plus.real),
            "irreg_plus_im": float(irreg_plus.imag),
            "irreg_mag_nch": irreg_mag_nch,
            "rad_rel_len": rad_rel_len,
            "flags": int(flags),
            "pad_tail_": 0,
            "irreg_mag": irreg_mag_ptr,
            "rad_rel": rad_rel_ptr,
        },
    )


def pack_phagen_desc(
    capi: _CAPI,
    *,
    n_atoms: int,
    n_types: int,
    lmaxt: int,
    ihole: int,
    l0i: int,
    charelx_ex: int,
    i_exc_pot: int,
    i_relc: int,
    lmax_mode: int,
    e_kin_ry: float,
    gamma_ry: float,
    ovlpfac: float,
    hydrogen_radius_ang: float,
    coords_f: Any,
    z_arr: Any,
    grp_arr: Any,
    rep_arr: Any,
    ion_arr: Any,
    use_nr_limit: int = 0,
    b_xc_mode: int = 0,
    flags: int = 0,
    b_xc_type_ry: Any | None = None,
    theta_m_rad: Any | None = None,
    phi_m_rad: Any | None = None,
    mt_radius_ang: Any | None = None,
    mt_radius_scale: Any | None = None,
) -> tuple[Any, tuple[Any, ...]]:
    """Allocate a ``msspec_phagen_desc_t`` with keepalive tuple for referenced buffers."""
    ffi = capi.ffi
    bxc_ptr = ffi.NULL if b_xc_type_ry is None else ffi.cast("double *", b_xc_type_ry.ctypes.data)
    thm_ptr = ffi.NULL if theta_m_rad is None else ffi.cast("double *", theta_m_rad.ctypes.data)
    phm_ptr = ffi.NULL if phi_m_rad is None else ffi.cast("double *", phi_m_rad.ctypes.data)
    mtr_ptr = ffi.NULL if mt_radius_ang is None else ffi.cast("double *", mt_radius_ang.ctypes.data)
    mts_ptr = (
        ffi.NULL if mt_radius_scale is None else ffi.cast("double *", mt_radius_scale.ctypes.data)
    )
    desc = ffi.new(
        "msspec_phagen_desc_t *",
        {
            "struct_size": int(ffi.sizeof("msspec_phagen_desc_t")),
            "n_atoms": int(n_atoms),
            "n_types": int(n_types),
            "lmaxt": int(lmaxt),
            "ihole": int(ihole),
            "l0i": int(l0i),
            "charelx_ex": int(charelx_ex),
            "i_exc_pot": int(i_exc_pot),
            "i_relc": int(i_relc),
            "lmax_mode": int(lmax_mode),
            "use_nr_limit": int(use_nr_limit),
            "b_xc_mode": int(b_xc_mode),
            "flags": int(flags),
            "pad_": 0,
            "e_kin_ry": float(e_kin_ry),
            "gamma_ry": float(gamma_ry),
            "ovlpfac": float(ovlpfac),
            "hydrogen_radius_ang": float(hydrogen_radius_ang),
            "coords_ang": ffi.cast("double *", coords_f.ctypes.data),
            "z_atoms": ffi.cast("int32_t *", z_arr.ctypes.data),
            "groupn_1based": ffi.cast("int32_t *", grp_arr.ctypes.data),
            "rep_idx_1based": ffi.cast("int32_t *", rep_arr.ctypes.data),
            "ionicity_by_z": ffi.cast("double *", ion_arr.ctypes.data),
            "b_xc_type_ry": bxc_ptr,
            "theta_m_rad": thm_ptr,
            "phi_m_rad": phm_ptr,
            "mt_radius_ang": mtr_ptr,
            "mt_radius_scale": mts_ptr,
        },
    )
    keep = (
        coords_f,
        z_arr,
        grp_arr,
        rep_arr,
        ion_arr,
        b_xc_type_ry,
        theta_m_rad,
        phi_m_rad,
        mt_radius_ang,
        mt_radius_scale,
    )
    return desc, keep


def pack_ext_pot_desc(
    capi: _CAPI,
    *,
    n_types: int,
    nr_max: int,
    lmaxt: int,
    ihole: int,
    l0i: int,
    e_ry: float,
    vcon_re_ry: float,
    vcon_im_ry: float,
    z_types: Any,
    nr_type: Any,
    r_mt_bohr: Any,
    r_mesh_bohr: Any,
    v_avg_ry: Any,
    b_xc_ry: Any,
    theta_m_rad: Any,
    phi_m_rad: Any,
    use_nr_limit: int = 0,
    flags: int = 0,
) -> tuple[Any, tuple[Any, ...]]:
    """Allocate a ``msspec_ext_pot_desc_t`` with keepalive tuple for referenced buffers."""
    ffi = capi.ffi
    desc = ffi.new(
        "msspec_ext_pot_desc_t *",
        {
            "struct_size": int(ffi.sizeof("msspec_ext_pot_desc_t")),
            "n_types": int(n_types),
            "nr_max": int(nr_max),
            "lmaxt": int(lmaxt),
            "ihole": int(ihole),
            "l0i": int(l0i),
            "use_nr_limit": int(use_nr_limit),
            "flags": int(flags),
            "e_ry": float(e_ry),
            "vcon_re_ry": float(vcon_re_ry),
            "vcon_im_ry": float(vcon_im_ry),
            "z_types": ffi.cast("int32_t *", z_types.ctypes.data),
            "nr_type": ffi.cast("int32_t *", nr_type.ctypes.data),
            "r_mt_bohr": ffi.cast("double *", r_mt_bohr.ctypes.data),
            "r_mesh_bohr": ffi.cast("double *", r_mesh_bohr.ctypes.data),
            "v_avg_ry": ffi.cast("double *", v_avg_ry.ctypes.data),
            "b_xc_ry": ffi.cast("double *", b_xc_ry.ctypes.data),
            "theta_m_rad": ffi.cast("double *", theta_m_rad.ctypes.data),
            "phi_m_rad": ffi.cast("double *", phi_m_rad.ctypes.data),
        },
    )
    keep = (z_types, nr_type, r_mt_bohr, r_mesh_bohr, v_avg_ry, b_xc_ry, theta_m_rad, phi_m_rad)
    return desc, keep


def pack_eig_desc(
    capi: _CAPI,
    *,
    method: int = 0,
    max_iter: int = 200,
    block_size: int = 6,
    legacy_compat: int = 0,
    tol: float = 1e-10,
) -> Any:
    """Allocate a ``msspec_eig_desc_t`` descriptor."""
    ffi = capi.ffi
    return ffi.new(
        "msspec_eig_desc_t *",
        {
            "struct_size": int(ffi.sizeof("msspec_eig_desc_t")),
            "method": int(method),
            "max_iter": int(max_iter),
            "block_size": int(block_size),
            "legacy_compat": int(legacy_compat),
            "pad_": 0,
            "tol": float(tol),
        },
    )
