"""Low-level cffi ABI bindings to libmsspec_spec and packaged msspec-phagen."""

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

EXPECTED_ABI_VERSION = 4


def _library_filename() -> str:
    if os.name == "nt":
        return "msspec_spec.dll"
    if os.uname().sysname == "Darwin":
        return "libmsspec_spec.dylib"
    return "libmsspec_spec.so"


def find_library_path() -> Path:
    """Locate the compiled ``libmsspec_spec`` shared library.

    Supports both wheel installs (``msspec/_libs`` beside ``__init__.py``) and
    ``scikit-build-core`` redirect editable installs (installed in ``platlib``).
    """
    filename = _library_filename()
    candidates = [
        Path(__file__).resolve().parent / "_libs" / filename,
        Path(sysconfig.get_path("platlib")) / "msspec" / "_libs" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def find_phagen_executable() -> Path:
    """Locate the packaged ``msspec-phagen`` standalone executable."""
    exe_name = "msspec-phagen.exe" if os.name == "nt" else "msspec-phagen"
    candidates = [
        Path(__file__).resolve().parent / "_libs" / exe_name,
        Path(sysconfig.get_path("platlib")) / "msspec" / "_libs" / exe_name,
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


@contextmanager
def single_thread_blas() -> Iterator[None]:
    """Limit BLAS/OpenMP thread pools to 1 thread to prevent oversubscription."""
    with threadpool_limits(limits=1):
        yield
