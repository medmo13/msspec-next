"""Isolated subprocess bridge for the legacy phagen executable and output parsers."""

from __future__ import annotations

import contextlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class PhagenOutput:
    """Parsed T-matrix and radial-integral outputs from a phagen run."""

    energies_ev: NDArray[np.float64]
    wavenumbers_ang_inv: NDArray[np.complex128]
    lmax_per_type: NDArray[np.int32]
    tl_raw: str
    rad_raw: str | None
    clus_raw: str | None


def parse_tmatrix_tl(text: str) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """Extract kinetic energies (eV) and max ``l`` values from a ``tmatrix.tl`` text."""
    energies: list[float] = []
    lmax_vals: list[int] = []
    for line in text.splitlines():
        if "EK" in line.upper() and "=" in line:
            parts = line.split("=")[-1].split()
            if parts:
                with contextlib.suppress(ValueError):
                    energies.append(float(parts[0].replace("D", "E").replace("d", "e")))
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
    """Run an external ``phagen`` binary in an isolated working directory.

    Using a subprocess guarantees legacy Fortran ``STOP`` calls and ``COMMON``
    block state cannot crash or contaminate the host Python process.
    """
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
