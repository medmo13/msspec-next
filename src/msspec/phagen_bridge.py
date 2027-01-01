"""Isolated subprocess bridge and full numerical parsers for phagen outputs."""

from __future__ import annotations

import contextlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms
from numpy.typing import NDArray

from msspec.cluster import Cluster

_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][-+]?\d+)?")


@dataclass(frozen=True, slots=True)
class TMatrixData:
    """Parsed T-matrix data matching ``spec``'s internal convention (``conj`` applied)."""

    k_wave: complex
    lmax_type: NDArray[np.int32]
    tl: NDArray[np.complex128]  # shape (lmax_global + 1, n_types), Fortran order
    n_types: int
    lmax_global: int


@dataclass(frozen=True, slots=True)
class DiracTMatrixData:
    """Relativistic (kappa-resolved) T-matrix matching ``spec``'s internal convention."""

    k_wave: complex
    lmax_type: NDArray[np.int32]
    tl_kappa: NDArray[np.complex128]  # shape (2 * lmax_global + 1, n_types), Fortran order
    n_types: int
    lmax_global: int
    rad_minus: complex = 0.0j
    rad_plus: complex = 0.0j
    irreg_minus: complex = 0.0j
    irreg_plus: complex = 0.0j
    t_mat_mag: NDArray[np.complex128] | None = None  # shape (nch_max, nch_max, n_types), Fortran
    irreg_mag: NDArray[np.complex128] | None = None  # shape (nch_max, nch_max), Fortran
    rad_rel: NDArray[np.complex128] | None = None  # shape (4,) kappa_f-resolved (P_c, Q_c) radials


@dataclass(frozen=True, slots=True)
class RadialData:
    """Parsed regular radial transition integrals from ``tmatrix.rad``."""

    regular: NDArray[np.complex128]  # shape (5,): [li-1, li+1, li-2, li, li+2]
    irreg_minus: complex = 0.0j
    irreg_plus: complex = 0.0j


@dataclass(frozen=True, slots=True)
class PhagenOutput:
    """Parsed T-matrix and radial-integral outputs from a phagen run."""

    energies_ev: NDArray[np.float64]
    wavenumbers_ang_inv: NDArray[np.complex128]
    lmax_per_type: NDArray[np.int32]
    tl_raw: str
    rad_raw: str | None
    clus_raw: str | None


def _parse_float(tok: str) -> float:
    return float(tok.replace("D", "E").replace("d", "e"))


def load_tmatrix_tl(path: Path | str, conjugate: bool = True) -> TMatrixData:
    """Parse an old MsSpec/phagen ``tmatrix.tl`` file into NumPy arrays.

    When ``conjugate=True`` (default), applies ``CONJG`` to both ``k`` and ``t_l``
    exactly matching ``read_ext_files.f90:221-222``.
    """
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        raise ValueError(f"Empty tmatrix file: {path}")

    header_tokens = lines[0].split()
    if not header_tokens:
        raise ValueError(f"Blank header line in tmatrix file: {path}")
    try:
        n_types = int(header_tokens[0])
    except ValueError as exc:
        raise ValueError(f"Invalid atom-type count in {path}: {lines[0]!r}") from exc
    if n_types < 1:
        raise ValueError(f"Invalid atom-type count {n_types} in {path}")

    lmax_list: list[int] = []
    idx = 1
    while idx < len(lines) and len(lmax_list) < n_types:
        toks = lines[idx].split()
        if all(t.isdigit() for t in toks) and toks:
            lmax_list.extend(int(t) for t in toks)
            idx += 1
        else:
            break
    if len(lmax_list) < n_types:
        raise ValueError(f"Expected {n_types} lmax values in {path}, got {len(lmax_list)}")
    lmax_list = lmax_list[:n_types]

    lmax_arr = np.asarray(lmax_list, dtype=np.int32)
    lmax_global = int(np.max(lmax_arr))
    tl = np.zeros((lmax_global + 1, n_types), dtype=np.complex128, order="F")
    k_val = 0.0 + 0.0j

    for ityp in range(n_types):
        while idx < len(lines) and "ATOM" not in lines[idx].upper():
            idx += 1
        if idx >= len(lines):
            raise ValueError(f"Unexpected EOF waiting for ATOM {ityp + 1} header in {path}")
        idx += 1  # skip "---- ATOM n ----" line
        for l_val in range(int(lmax_arr[ityp]) + 1):
            while idx < len(lines) and not lines[idx].strip():
                idx += 1
            if idx >= len(lines):
                raise ValueError(
                    f"Unexpected EOF reading TL row (atom {ityp + 1}, l={l_val}) in {path}"
                )
            nums = [_parse_float(t) for t in _FLOAT_RE.findall(lines[idx])]
            if len(nums) < 4:
                raise ValueError(f"Malformed TL row at line {idx + 1} in {path}: {lines[idx]!r}")
            k_raw = complex(nums[0], nums[1])
            tl_raw = complex(nums[2], nums[3])
            k_val = np.conj(k_raw) if conjugate else k_raw
            tl[l_val, ityp] = np.conj(tl_raw) if conjugate else tl_raw
            idx += 1

    return TMatrixData(
        k_wave=complex(k_val),
        lmax_type=lmax_arr,
        tl=tl,
        n_types=n_types,
        lmax_global=lmax_global,
    )


def load_tmatrix_rad(path: Path | str, conjugate: bool = True) -> RadialData:
    """Parse regular radial integrals from an old MsSpec/phagen ``tmatrix.rad`` file.

    When ``conjugate=True`` (default), applies ``CONJG`` matching ``read_ext_files.f90``
    and old MsSpec's ``tmatrix.tl``/``tmatrix.rad`` phase convention.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if "regular" in line.lower():
            nums = [_parse_float(t) for t in _FLOAT_RE.findall(line)]
            if len(nums) >= 10:
                vals = np.array(
                    [complex(nums[2 * i], nums[2 * i + 1]) for i in range(5)],
                    dtype=np.complex128,
                )
                return RadialData(regular=np.conj(vals) if conjugate else vals)
    raise ValueError(f"Could not find 'regular' radial integral row in {path}")


def load_cluster_clu(
    path: Path | str,
    absorber_idx: int = 0,
    uj2: float | NDArray[np.float64] = 0.0,
) -> tuple[Cluster, NDArray[np.int32]]:
    """Parse an old MsSpec ``cluster.clu`` file into a ``Cluster`` and 1-based type array.

    Returns ``(cluster, atom_types_1based)`` keeping the exact coordinates (in Å)
    from ``cluster.clu``.
    """
    lines = [
        ln.strip()
        for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip()
    ]
    if len(lines) < 2:
        raise ValueError(f"Empty cluster file: {path}")

    # First line is format flag (2 = Angstrom, 1 = Bohr)
    ipha = int(lines[0].split()[0])
    scale = 0.529177210903 if ipha == 1 else 1.0

    numbers: list[int] = []
    positions: list[list[float]] = []
    types_1based: list[int] = []
    for line in lines[1:]:
        parts = line.split()
        if len(parts) < 7:
            continue
        numbers.append(int(parts[2]))
        positions.append(
            [float(parts[3]) * scale, float(parts[4]) * scale, float(parts[5]) * scale]
        )
        types_1based.append(int(parts[6]))

    n = len(numbers)
    if isinstance(uj2, (int, float)):
        uj2_arr = np.full(n, float(uj2), dtype=np.float64)
    else:
        uj2_arr = np.asarray(uj2, dtype=np.float64)

    atoms = Atoms(numbers=numbers, positions=positions)
    clu = Cluster(atoms=atoms, absorber=absorber_idx, mean_square_vibration=uj2_arr)
    return clu, np.asarray(types_1based, dtype=np.int32)


def parse_tmatrix_tl(text: str) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """Extract kinetic energies (eV) and max ``l`` values from a ``tmatrix.tl`` text."""
    energies: list[float] = []
    lmax_vals: list[int] = []
    for line in text.splitlines():
        if "EK" in line.upper() and "=" in line:
            parts = line.split("=")[-1].split()
            if parts:
                with contextlib.suppress(ValueError):
                    energies.append(_parse_float(parts[0]))
        if "LMAX" in line.upper() and "=" in line:
            parts = line.split("=")[-1].split()
            for tok in parts:
                if tok.isdigit():
                    lmax_vals.append(int(tok))
    return (
        np.asarray(energies, dtype=np.float64),
        np.asarray(lmax_vals, dtype=np.int32),
    )


def run_phagen_subprocess(
    executable: Path | str,
    workdir: Path | str,
    stdin_text: str | None = None,
    timeout_s: float = 300.0,
) -> PhagenOutput:
    """Run an external ``phagen`` binary in an isolated working directory."""
    exe = Path(executable).resolve()
    cwd = Path(workdir).resolve()
    if not exe.exists():
        raise FileNotFoundError(f"phagen executable not found: {exe}")
    if not cwd.is_dir():
        raise NotADirectoryError(f"Working directory does not exist: {cwd}")

    proc = subprocess.run(
        [str(exe)],
        cwd=cwd,
        input=stdin_text,
        text=True,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"phagen failed with exit code {proc.returncode}:\n{proc.stderr[-2000:]}"
        )

    tl_path = cwd / "tmatrix.tl"
    if not tl_path.exists():
        tl_path = cwd / "fort.35"
    if not tl_path.exists():
        raise FileNotFoundError(f"No tmatrix.tl or fort.35 found in {cwd}")

    tl_text = tl_path.read_text(encoding="utf-8", errors="replace")
    energies, lmax_vals = parse_tmatrix_tl(tl_text)

    rad_path = cwd / "tmatrix.rad"
    if not rad_path.exists():
        rad_path = cwd / "fort.55"
    rad_text = rad_path.read_text(encoding="utf-8", errors="replace") if rad_path.exists() else None

    clus_path = cwd / "clus" / "clus.out"
    clus_text = (
        clus_path.read_text(encoding="utf-8", errors="replace") if clus_path.exists() else None
    )

    return PhagenOutput(
        energies_ev=energies,
        wavenumbers_ang_inv=np.array([], dtype=np.complex128),
        lmax_per_type=lmax_vals,
        tl_raw=tl_text,
        rad_raw=rad_text,
        clus_raw=clus_text,
    )
