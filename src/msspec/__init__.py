"""Modern Fortran 2008+ and Python/ASE multiple-scattering spectroscopy engine."""

from __future__ import annotations

from msspec import (
    aed,
    cluster,
    config,
    data,
    eig,
    leed,
    math,
    ped,
    phagen,
    phagen_bridge,
    results,
    rfactor,
    sweep,
    xas,
)
from msspec.aed import AEDConfig, run_aed, run_aed_from_atoms, scan_aed_stereogram, scan_aed_theta
from msspec.cluster import Cluster, EmptySphere, add_empty_spheres, hemispherical_cluster
from msspec.leed import LEEDConfig, LEEDResult, run_leed, scan_leed_iv
from msspec.ped import (
    run_ped,
    run_ped_dirac,
    run_ped_dirac_from_atoms,
    run_ped_from_atoms,
    run_ped_multi_emitter,
    scan_energy,
    scan_phi,
    scan_stereogram,
    scan_theta,
)
from msspec.results import EIGResult, EnergyScanResult, PEDResult
from msspec.xas import (
    XASConfig,
    XASResult,
    XMCDResult,
    run_xas,
    run_xas_dirac_point,
    run_xas_point,
    run_xmcd,
)

__version__ = "0.0.18"

__all__ = [
    "__version__",
    "AEDConfig",
    "Cluster",
    "EIGResult",
    "EmptySphere",
    "EnergyScanResult",
    "LEEDConfig",
    "LEEDResult",
    "PEDResult",
    "XASConfig",
    "XASResult",
    "XMCDResult",
    "add_empty_spheres",
    "aed",
    "cluster",
    "config",
    "data",
    "eig",
    "hemispherical_cluster",
    "leed",
    "math",
    "ped",
    "phagen",
    "phagen_bridge",
    "results",
    "rfactor",
    "run_aed",
    "run_aed_from_atoms",
    "run_leed",
    "run_ped",
    "run_ped_dirac",
    "run_ped_dirac_from_atoms",
    "run_ped_from_atoms",
    "run_ped_multi_emitter",
    "run_xas",
    "run_xas_dirac_point",
    "run_xas_point",
    "run_xmcd",
    "scan_aed_stereogram",
    "scan_aed_theta",
    "scan_energy",
    "scan_leed_iv",
    "scan_phi",
    "scan_stereogram",
    "scan_theta",
    "sweep",
    "xas",
]
