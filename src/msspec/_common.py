"""Shared internal helpers across spectroscopy driver modules."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from msspec.cluster import Cluster
from msspec.config import MeanFreePathModel, MSAlgorithm
from msspec.data import parse_level

ALGO_CODE: dict[MSAlgorithm, int] = {
    MSAlgorithm.MI: 0,
    MSAlgorithm.SM: 1,
    MSAlgorithm.SE: 2,
    MSAlgorithm.RE: 3,
    MSAlgorithm.CE: 4,
    MSAlgorithm.GMRES: 5,
}

_MFP_CODE: dict[MeanFreePathModel, int] = {
    MeanFreePathModel.OFF: -1,
    MeanFreePathModel.NUMERIC: 0,
    MeanFreePathModel.SEAH_DENCH: 2,
}


def mfp_code(model: MeanFreePathModel) -> int:
    """Map ``MeanFreePathModel`` to Fortran integer code."""
    if model == MeanFreePathModel.MONO:
        raise NotImplementedError("MeanFreePathModel.MONO is not implemented")
    if model not in _MFP_CODE:
        raise ValueError(f"Unsupported mean_free_path model: {model!r}")
    return _MFP_CODE[model]


def extract_cluster_arrays(
    cluster: Cluster,
) -> tuple[
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.int32] | None,
]:
    """Convert optional per-atom angular cones and RA cutoffs to C-contiguous buffers."""
    cos_fwd = (
        None
        if cluster.forward_angle is None
        else np.ascontiguousarray(np.cos(np.deg2rad(cluster.forward_angle)), dtype=np.float64)
    )
    cos_bwd = (
        None
        if cluster.backward_angle is None
        else np.ascontiguousarray(np.cos(np.deg2rad(cluster.backward_angle)), dtype=np.float64)
    )
    ra_atom = (
        None
        if cluster.ra_cutoff is None
        else np.ascontiguousarray(cluster.ra_cutoff, dtype=np.int32)
    )
    return cos_fwd, cos_bwd, ra_atom


def level_to_kappa_sel(level: str) -> int:
    """Return Dirac ``kappa`` for an explicit ``j`` notation, or ``0`` for a full shell."""
    if "/" not in level:
        return 0
    _, li, ji, _ = parse_level(level)
    return -(li + 1) if ji > li else li


def resolve_site_mag_direction_deg(
    mag_dir: tuple[float, float] | dict[str, tuple[float, float]],
    label: str,
    symbol: str,
) -> tuple[float, float]:
    """Resolve ``(theta_m_deg, phi_m_deg)`` for a site given global tuple or per-site dict."""
    if isinstance(mag_dir, dict):
        if label in mag_dir:
            return (float(mag_dir[label][0]), float(mag_dir[label][1]))
        if symbol in mag_dir:
            return (float(mag_dir[symbol][0]), float(mag_dir[symbol][1]))
        return (0.0, 0.0)
    return (float(mag_dir[0]), float(mag_dir[1]))


def cone_quadrature_offsets(
    acceptance_fwhm_deg: float, sampling: str
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return concentric-ring unit-sphere offsets ``(alpha_rad, az_rad, weights)``."""
    fwhm_to_sigma = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    sigma_deg = float(acceptance_fwhm_deg) * fwhm_to_sigma
    rings = {"low": (6,), "medium": (6, 12), "high": (6, 12, 18)}[sampling]
    alphas = [0.0]
    azs = [0.0]
    for ir, n_ring in enumerate(rings, start=1):
        ring_deg = sigma_deg * (ir / len(rings)) * 1.5
        for j in range(n_ring):
            alphas.append(float(np.deg2rad(ring_deg)))
            azs.append(float(2.0 * np.pi * j / n_ring))
    a_arr = np.asarray(alphas, dtype=np.float64)
    z_arr = np.asarray(azs, dtype=np.float64)
    sigma_rad = max(float(np.deg2rad(sigma_deg)), 1e-12)
    w = np.exp(-0.5 * (a_arr / sigma_rad) ** 2)
    w /= np.sum(w)
    return a_arr, z_arr, w


def expand_cone_angles(
    th_deg: NDArray[np.float64],
    ph_deg: NDArray[np.float64],
    acceptance_fwhm_deg: float,
    sampling: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Expand ``(theta, phi)`` scan points with rotated Gaussian acceptance quadrature."""
    alphas, azs, weights = cone_quadrature_offsets(acceptance_fwhm_deg, sampling)
    th_out: list[float] = []
    ph_out: list[float] = []
    for t_d, p_d in zip(th_deg, ph_deg, strict=True):
        t0 = float(np.deg2rad(t_d))
        p0 = float(np.deg2rad(p_d))
        e_r = np.array([np.sin(t0) * np.cos(p0), np.sin(t0) * np.sin(p0), np.cos(t0)])
        e_t = np.array([np.cos(t0) * np.cos(p0), np.cos(t0) * np.sin(p0), -np.sin(t0)])
        e_p = np.array([-np.sin(p0), np.cos(p0), 0.0])
        for al, az in zip(alphas, azs, strict=True):
            v = np.cos(al) * e_r + np.sin(al) * (np.cos(az) * e_t + np.sin(az) * e_p)
            v /= np.linalg.norm(v)
            th_out.append(float(np.rad2deg(np.arccos(np.clip(v[2], -1.0, 1.0)))))
            ph_out.append(float(np.rad2deg(np.arctan2(v[1], v[0]))))
    return (
        np.ascontiguousarray(th_out, dtype=np.float64),
        np.ascontiguousarray(ph_out, dtype=np.float64),
        weights,
    )
