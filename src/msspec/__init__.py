"""Modern Fortran 2008+ and Python/ASE multiple-scattering spectroscopy engine."""

from __future__ import annotations

from msspec import (
    cluster,
    config,
    data,
    eig,
    math,
    ped,
    phagen,
    phagen_bridge,
    results,
    rfactor,
    sweep,
)
from msspec.cluster import Cluster, EmptySphere, add_empty_spheres, hemispherical_cluster
from msspec.ped import (
    run_ped,
    run_ped_from_atoms,
    run_ped_multi_emitter,
    scan_energy,
    scan_phi,
    scan_stereogram,
    scan_theta,
)
from msspec.results import EIGResult, EnergyScanResult, PEDResult

__version__ = "0.0.8"

__all__ = [
    "__version__",
    "Cluster",
    "EIGResult",
    "EmptySphere",
    "EnergyScanResult",
    "PEDResult",
    "add_empty_spheres",
    "cluster",
    "config",
    "data",
    "eig",
    "hemispherical_cluster",
    "math",
    "ped",
    "phagen",
    "phagen_bridge",
    "results",
    "rfactor",
    "run_ped",
    "run_ped_from_atoms",
    "run_ped_multi_emitter",
    "scan_energy",
    "scan_phi",
    "scan_stereogram",
    "scan_theta",
    "sweep",
]
