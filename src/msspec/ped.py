"""High-level PED/XPD/PhD calculation entry point backed by libmsspec_spec."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from msspec._capi import get_capi
from msspec.cluster import Cluster
from msspec.config import MeanFreePathModel, MSAlgorithm, ParityMode, PEDConfig
from msspec.data import parse_level
from msspec.phagen import compute_potential_and_tmatrix
from msspec.phagen_bridge import RadialData, TMatrixData
from msspec.results import PEDResult

_ALGO_CODE = {
    MSAlgorithm.MI: 0,
    MSAlgorithm.SM: 1,
    MSAlgorithm.SE: 2,
    MSAlgorithm.RE: 3,
    MSAlgorithm.CE: 4,
}

_MFP_CODE = {
    MeanFreePathModel.OFF: -1,
    MeanFreePathModel.NUMERIC: 0,
    MeanFreePathModel.SEAH_DENCH: 2,
}


def run_ped(
    cluster: Cluster,
    atom_types_1based: NDArray[np.int32],
    tmatrix: TMatrixData,
    radial: RadialData,
    config: PEDConfig,
    theta_deg: ArrayLike,
    phi_deg: ArrayLike,
    *,
    initl: int = 2,
    ipotc: int = 1,
    z_surf: float | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    scan_is_theta: bool = True,
) -> PEDResult:
    """Run an in-memory PED scan via the clean-room Fortran 2008+ ``libspec`` engine."""
    if config.solver.algorithm not in _ALGO_CODE:
        raise ValueError(f"Unsupported algorithm: {config.solver.algorithm.value!r}")

    th = np.ascontiguousarray(theta_deg, dtype=np.float64)
    ph = np.ascontiguousarray(phi_deg, dtype=np.float64)
    if th.shape != ph.shape or th.ndim != 1 or th.size == 0:
        raise ValueError("theta_deg and phi_deg must be non-empty 1D arrays of matching length")

    n_atoms = len(cluster)
    coords_f = np.asfortranarray(cluster.atoms.get_positions().T, dtype=np.float64)
    atypes = np.ascontiguousarray(atom_types_1based, dtype=np.int32)
    if atypes.shape != (n_atoms,):
        raise ValueError(f"atom_types_1based must have shape ({n_atoms},)")
    uj2 = (
        np.zeros(n_atoms, dtype=np.float64)
        if cluster.mean_square_vibration is None
        else np.ascontiguousarray(cluster.mean_square_vibration, dtype=np.float64)
    )

    if z_surf is None:
        z_surf = float(np.max(cluster.atoms.get_positions()[:, 2]))

    _, li, _, _ = parse_level(config.level)
    istep_lf = abs(int(initl))
    if initl == -1:
        lf1, lf2 = max(0, li - 1), max(0, li - 1)
    elif initl == 1:
        lf1, lf2 = li + 1, li + 1
    else:
        lf1, lf2 = max(0, li - 1), li + 1
        istep_lf = 2 if li > 0 else 1

    rad_minus = complex(radial.regular[0]) if li > 0 else 0.0j
    rad_plus = complex(radial.regular[1])

    tl_f = np.asfortranarray(tmatrix.tl, dtype=np.complex128)
    lmax_t = np.ascontiguousarray(tmatrix.lmax_type, dtype=np.int32)

    direct = np.empty(th.size, dtype=np.float64)
    cross = np.empty(th.size, dtype=np.float64)

    capi = get_capi()
    ipol_map = {
        "none": 0,
        "linear_qoz": 1,
        "linear_xoy": -1,
        "circular_left": 2,
        "circular_right": -2,
    }
    ipol = ipol_map.get(config.source.polarization.value, 0)
    imod = 1 if config.detector.rotate_sample else 0
    imfp = _MFP_CODE.get(config.solver.mean_free_path, 2)
    xmfp0 = 15.0 if config.solver.mfp_ang is None else float(config.solver.mfp_ang)
    legacy_flag = 1 if config.solver.parity_mode == ParityMode.LEGACY_COMPAT else 0

    ierr = int(
        capi.lib.msspec_ped_scan(
            n_atoms,
            cluster.absorber + 1,
            capi.ffi.cast("double *", coords_f.ctypes.data),
            capi.ffi.cast("int32_t *", atypes.ctypes.data),
            capi.ffi.cast("double *", uj2.ctypes.data),
            float(z_surf),
            tmatrix.n_types,
            tmatrix.lmax_global,
            capi.ffi.cast("int32_t *", lmax_t.ctypes.data),
            float(tmatrix.k_wave.real),
            float(tmatrix.k_wave.imag),
            int(ipotc),
            capi.ffi.cast("double _Complex *", tl_f.ctypes.data),
            int(li),
            int(lf1),
            int(lf2),
            int(istep_lf),
            int(ipol),
            int(imod),
            int(imfp),
            int(_ALGO_CODE[config.solver.algorithm]),
            int(config.solver.scattering_order),
            int(config.solver.renorm_mode),
            int(config.solver.renorm_order),
            float(config.solver.renorm_omega.real),
            float(config.solver.renorm_omega.imag),
            int(config.solver.ce_group_size),
            int(legacy_flag),
            int(idwsph),
            int(iatts),
            float(config.kinetic_energy_ev),
            float(config.source.photon_energy_ev),
            float(config.muffin_tin.interstitial_potential_ev),
            float(xmfp0),
            float(config.source.theta_deg),
            float(config.source.phi_deg),
            float(th[0]),
            float(ph[0]),
            1 if scan_is_theta else 0,
            float(rad_minus.real),
            float(rad_minus.imag),
            float(rad_plus.real),
            float(rad_plus.imag),
            int(th.size),
            capi.ffi.cast("double *", th.ctypes.data),
            capi.ffi.cast("double *", ph.ctypes.data),
            capi.ffi.cast("double *", direct.ctypes.data),
            capi.ffi.cast("double *", cross.ctypes.data),
        )
    )
    if ierr != 0:
        raise RuntimeError(f"msspec_ped_scan failed with ierr={ierr}")

    return PEDResult(
        theta_deg=th,
        phi_deg=ph,
        energy_ev=config.kinetic_energy_ev,
        direct_signal=direct,
        cross_section=cross,
        algorithm=config.solver.algorithm.value,
        metadata=config.to_canonical_dict(),
    )


def run_ped_from_atoms(
    cluster: Cluster,
    config: PEDConfig,
    theta_deg: ArrayLike,
    phi_deg: ArrayLike,
    *,
    workdir: Path | str | None = None,
    keep_workdir: bool = False,
    initl: int = 2,
    ipotc: int = 1,
    idwsph: int = 0,
    iatts: int = 1,
    scan_is_theta: bool = True,
    lmaxt_override: int | None = None,
) -> PEDResult:
    """End-to-end PED calculation from a ``Cluster`` (ASE ``Atoms``) with zero legacy binaries.

    Runs the packaged ``msspec-phagen`` executable in an isolated directory, loads
    ``tmatrix.tl``, ``tmatrix.rad``, and ``cluster.clu`` into NumPy arrays, and
    executes the clean-room Fortran 2008+ ``libspec`` solver.
    """
    bundle = compute_potential_and_tmatrix(
        cluster,
        config,
        workdir=workdir,
        keep_workdir=keep_workdir,
        lmaxt_override=lmaxt_override,
    )
    z_surf = float(np.max(bundle.cluster.atoms.positions[:, 2]))
    return run_ped(
        bundle.cluster,
        bundle.atom_types_1based,
        bundle.tmatrix,
        bundle.radial,
        config,
        theta_deg,
        phi_deg,
        initl=initl,
        ipotc=ipotc,
        z_surf=z_surf,
        idwsph=idwsph,
        iatts=iatts,
        scan_is_theta=scan_is_theta,
    )
