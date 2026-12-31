"""E6: Engineering, version-lock, static BSS, zero-STOP, and zero-F77 gates."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import msspec
from msspec._capi import find_library_path

_EXCLUDED_DIRS = {
    ".venv",
    ".git",
    "build",
    "site",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".hypothesis",
    "dist",
}
_BANNED_F77_SUFFIXES = {".f", ".for", ".f77", ".inc"}
_BANNED_LEGACY_FLAGS = ("-std=legacy", "-fallow-argument-mismatch")
_BANNED_F90_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("COMMON", re.compile(r"\bcommon\b", re.IGNORECASE)),
    ("EQUIVALENCE", re.compile(r"\bequivalence\b", re.IGNORECASE)),
    ("ERROR STOP", re.compile(r"\berror\s+stop\b", re.IGNORECASE)),
    ("STOP", re.compile(r"\bstop\b", re.IGNORECASE)),
    ("GO TO", re.compile(r"\bgo\s*to\b", re.IGNORECASE)),
)


def _is_excluded(rel_parts: tuple[str, ...]) -> bool:
    return any(part in _EXCLUDED_DIRS or part.startswith("build_") for part in rel_parts)


def _strip_fortran_comments_and_strings(line: str) -> str:
    """Strip Fortran free-form comments and string literals while keeping code tokens."""
    out: list[str] = []
    i = 0
    n = len(line)
    quote: str | None = None
    while i < n:
        ch = line[i]
        if quote is not None:
            if ch == quote:
                if i + 1 < n and line[i + 1] == quote:
                    i += 2
                    continue
                quote = None
                out.append(" ")
            i += 1
            continue
        if ch == "!":
            break
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _scan_banned_f90_constructs(repo_root: Path) -> list[str]:
    hits: list[str] = []
    fortran_dir = repo_root / "fortran"
    if not fortran_dir.exists():
        return hits
    for path in sorted(fortran_dir.rglob("*.f90")):
        rel = path.relative_to(repo_root)
        if _is_excluded(rel.parts):
            continue
        for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            code = _strip_fortran_comments_and_strings(raw)
            if not code.strip():
                continue
            for label, pat in _BANNED_F90_PATTERNS:
                if label == "STOP" and _BANNED_F90_PATTERNS[2][1].search(code):
                    continue
                if pat.search(code):
                    hits.append(f"{rel}:{lineno}: {label}: {raw.strip()}")
    return hits


def _parse_version(ver: str) -> tuple[int, int, int]:
    parts = ver.split(".")
    if len(parts) != 3:
        raise ValueError(f"Expected X.Y.Z semantic version, got {ver!r}")
    return int(parts[0]), int(parts[1]), int(parts[2])


def _scan_zero_f77(repo_root: Path) -> tuple[list[str], list[str]]:
    f77_files: list[str] = []
    for path in sorted(repo_root.rglob("*")):
        rel = path.relative_to(repo_root)
        if _is_excluded(rel.parts):
            continue
        if path.is_file() and path.suffix.lower() in _BANNED_F77_SUFFIXES:
            f77_files.append(str(rel))

    legacy_flags: list[str] = []
    cmake_path = repo_root / "CMakeLists.txt"
    if cmake_path.exists():
        cmake_txt = cmake_path.read_text(encoding="utf-8")
        for flag in _BANNED_LEGACY_FLAGS:
            if flag in cmake_txt:
                legacy_flags.append(flag)
    return f77_files, legacy_flags


def run_e6() -> dict[str, object]:
    """Run version-lock, static BSS, zero-STOP, zero-F77, and banned-F90 gates."""
    ver_tuple = _parse_version(msspec.__version__)
    version_ok = ver_tuple < (0, 1, 0) and ver_tuple >= (0, 0, 1)

    lib_path = find_library_path()
    lib_exists = lib_path.exists()
    bss_bytes = -1
    bss_ok = False
    stop_symbols: list[str] = []
    stop_ok = False

    if lib_exists:
        if shutil.which("size"):
            out = subprocess.check_output(["size", str(lib_path)], text=True)
            lines = out.strip().splitlines()
            if len(lines) >= 2:
                fields = lines[1].split()
                bss_bytes = int(fields[2])
                bss_ok = bss_bytes < 10 * 1024 * 1024
        if shutil.which("nm"):
            out = subprocess.check_output(["nm", "-u", str(lib_path)], text=True)
            for line in out.splitlines():
                if "gfortran_stop" in line:
                    stop_symbols.append(line.strip())
            stop_ok = len(stop_symbols) == 0

    repo_root = Path(__file__).resolve().parents[1]
    f77_files, legacy_flags = _scan_zero_f77(repo_root)
    banned_f90_hits = _scan_banned_f90_constructs(repo_root)
    zero_f77_ok = len(f77_files) == 0 and len(legacy_flags) == 0
    zero_banned_f90_ok = len(banned_f90_hits) == 0

    passed = version_ok and lib_exists and bss_ok and stop_ok and zero_f77_ok and zero_banned_f90_ok
    return {
        "tier": "E6",
        "name": "engineering_gates",
        "passed": passed,
        "version": msspec.__version__,
        "version_locked_below_0_1_0": version_ok,
        "library_path": str(lib_path),
        "library_exists": lib_exists,
        "static_bss_bytes": bss_bytes,
        "bss_limit_bytes": 10 * 1024 * 1024,
        "bss_ok": bss_ok,
        "fortran_stop_symbols": stop_symbols,
        "zero_stop_ok": stop_ok,
        "f77_files": f77_files,
        "legacy_compiler_flags": legacy_flags,
        "zero_f77_ok": zero_f77_ok,
        "banned_f90_hits": banned_f90_hits,
        "zero_banned_f90_ok": zero_banned_f90_ok,
    }
