"""Atomic binding-energy database, X-ray sources, and core-level helpers."""

from __future__ import annotations

import re
from enum import Enum

from ase.data import atomic_numbers

from msspec._data_tables import ELECTRON_BE as ELECTRON_BE


class XRaySource(float, Enum):
    """Standard laboratory soft X-ray photon energies in eV."""

    MG_KALPHA = 1253.6
    AL_KALPHA = 1486.6


# Experimental electron binding energies (eV) from the X-ray Data Booklet (1 <= Z <= 103).

_L_LETTERS = "spdfghiklmnoqrtuv"
_N_LETTERS = "klmnopqrstuv"
_LEVEL_RE = re.compile(r"^(?P<n>\d+)(?P<l>[spdfghiklmnoqrtuv])((?P<j>\d)/2)?$", re.IGNORECASE)


def parse_level(notation: str) -> tuple[int, int, float, str]:
    """Parse spectroscopic orbital notation (e.g. ``'2p3/2'``) into ``(n, l, j, xray_name)``.

    Returns
    -------
    tuple[int, int, float, str]
        ``(n, l, j, xray_name)`` where ``xray_name`` matches keys in ``ELECTRON_BE``
        (e.g. ``'l3'``).
    """
    m = _LEVEL_RE.match(notation.strip())
    if not m:
        raise ValueError(f"Invalid core-level notation: {notation!r}")
    n = int(m.group("n"))
    l_val = _L_LETTERS.index(m.group("l").lower())
    if l_val >= n:
        raise ValueError(f"Invalid angular momentum l={l_val} for shell n={n}")
    j1 = abs(l_val - 0.5)
    j2 = abs(l_val + 0.5)
    j_str = m.group("j")
    j_val = int(j_str) / 2.0 if j_str is not None else j1
    if j_val not in (j1, j2):
        raise ValueError(f"Invalid j={j_val} for l={l_val}")
    letter = _N_LETTERS[n - 1]
    xray_name = "k" if letter == "k" else f"{letter}{int((2 * (l_val + j_val) + 1) / 2)}"
    return n, l_val, j_val, xray_name


def edge_binding_energy(element: int | str, level: str) -> float:
    """Return experimental core-level binding energy (eV) from ``ELECTRON_BE``."""
    z = atomic_numbers[element] if isinstance(element, str) else int(element)
    if z not in ELECTRON_BE:
        raise KeyError(f"No binding energy data for element Z={z}")
    _, _, _, xray_name = parse_level(level)
    table = ELECTRON_BE[z]
    if xray_name not in table:
        raise KeyError(f"Level {level!r} ({xray_name!r}) not found for Z={z}")
    return float(table[xray_name])


def guess_kinetic_energy(
    element: int | str,
    level: str,
    photon_energy_ev: float = float(XRaySource.MG_KALPHA),
    work_function_ev: float = 4.5,
) -> float:
    """Estimate photoelectron kinetic energy in eV from binding energy and work function."""
    z = atomic_numbers[element] if isinstance(element, str) else int(element)
    if z not in ELECTRON_BE:
        raise KeyError(f"No binding energy data for element Z={z}")
    _, _, _, xray_name = parse_level(level)
    table = ELECTRON_BE[z]
    if xray_name not in table:
        raise KeyError(f"Level {level!r} ({xray_name!r}) not found for Z={z}")
    ke = float(photon_energy_ev) - float(table[xray_name]) - float(work_function_ev)
    if ke <= 0.0:
        raise ValueError(
            f"Negative/zero kinetic energy ({ke:.2f} eV) for Z={z}, level={level}, "
            f"photon={photon_energy_ev} eV"
        )
    return ke
