"""High-level polar, azimuthal, energy (PhD), stereogram, and multi-emitter PED scans."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from msspec.cluster import Cluster
from msspec.config import PEDConfig
from msspec.results import EnergyScanResult, PEDResult


def scan_theta(
    cluster: Cluster,
    config: PEDConfig,
    theta_deg: ArrayLike,
    phi_deg: float = 0.0,
    *,
    initl: int = 2,
    ipotc: int | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    lmaxt_override: int | None = None,
) -> PEDResult:
    """Run a 1D polar (``theta``) scan at fixed azimuth ``phi_deg``."""
    from msspec.ped import run_ped_from_atoms

    th = np.ascontiguousarray(theta_deg, dtype=np.float64)
    ph = np.full_like(th, float(phi_deg))
    return run_ped_from_atoms(
        cluster,
        config,
        th,
        ph,
        initl=initl,
        ipotc=ipotc,
        idwsph=idwsph,
        iatts=iatts,
        scan_is_theta=True,
        lmaxt_override=lmaxt_override,
    )


def scan_phi(
    cluster: Cluster,
    config: PEDConfig,
    theta_deg: float,
    phi_deg: ArrayLike,
    *,
    initl: int = 2,
    ipotc: int | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    lmaxt_override: int | None = None,
) -> PEDResult:
    """Run a 1D azimuthal (``phi``) scan at fixed polar angle ``theta_deg``."""
    from msspec.ped import run_ped_from_atoms

    ph = np.ascontiguousarray(phi_deg, dtype=np.float64)
    th = np.full_like(ph, float(theta_deg))
    return run_ped_from_atoms(
        cluster,
        config,
        th,
        ph,
        initl=initl,
        ipotc=ipotc,
        idwsph=idwsph,
        iatts=iatts,
        scan_is_theta=False,
        lmaxt_override=lmaxt_override,
    )


def scan_energy(
    cluster: Cluster,
    config: PEDConfig,
    kinetic_energies_ev: ArrayLike,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    *,
    initl: int = 2,
    ipotc: int | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    lmaxt_override: int | None = None,
) -> EnergyScanResult:
    """Run a fixed-angle photoelectron diffraction (PhD) kinetic-energy scan."""
    from msspec.config import resolve_ipotc
    from msspec.ped import run_ped, run_ped_dirac
    from msspec.phagen import PotentialCache

    energies = np.ascontiguousarray(kinetic_energies_ev, dtype=np.float64)
    if energies.ndim != 1 or energies.size == 0 or np.any(energies <= 0.0):
        raise ValueError("kinetic_energies_ev must be a non-empty 1D array of positive values")

    th = np.array([float(theta_deg)], dtype=np.float64)
    ph = np.array([float(phi_deg)], dtype=np.float64)
    direct = np.empty(energies.size, dtype=np.float64)
    cross = np.empty(energies.size, dtype=np.float64)
    spin_up_arr: NDArray[np.float64] | None = None
    spin_dn_arr: NDArray[np.float64] | None = None
    spin_pol_arr: NDArray[np.float64] | None = None
    use_dirac = config.muffin_tin.relativistic_mode == "dirac"
    ipotc_use = resolve_ipotc(ipotc, config.tmatrix.exchange_correlation)
    algorithm_name = (
        f"Dirac-{config.solver.algorithm.value}" if use_dirac else config.solver.algorithm.value
    )

    with PotentialCache(cluster, config, lmaxt_override=lmaxt_override) as cache:
        z_surf = float(np.max(cache.cluster.atoms.positions[:, 2]))
        for idx, e_ev in enumerate(energies):
            cfg_e = replace(config, kinetic_energy_ev=float(e_ev))
            if use_dirac:
                clu_out, grp_arr, dmat = cache.eval_dirac(
                    float(e_ev), lmaxt_override=lmaxt_override
                )
                res = run_ped_dirac(
                    clu_out,
                    grp_arr,
                    dmat,
                    cfg_e,
                    th,
                    ph,
                    initl=initl,
                    ipotc=ipotc_use,
                    z_surf=z_surf,
                    idwsph=idwsph,
                    iatts=iatts,
                    scan_is_theta=True,
                )
            else:
                bundle = cache.eval_scalar(float(e_ev), lmaxt_override=lmaxt_override)
                res = run_ped(
                    bundle.cluster,
                    bundle.atom_types_1based,
                    bundle.tmatrix,
                    bundle.radial,
                    cfg_e,
                    th,
                    ph,
                    initl=initl,
                    ipotc=ipotc_use,
                    z_surf=z_surf,
                    idwsph=idwsph,
                    iatts=iatts,
                    scan_is_theta=True,
                )
            if idx == 0:
                algorithm_name = res.algorithm
            direct[idx] = float(res.direct_signal[0])
            cross[idx] = float(res.cross_section[0])
            if res.spin_up is not None:
                if spin_up_arr is None:
                    spin_up_arr = np.empty(energies.size, dtype=np.float64)
                spin_up_arr[idx] = float(res.spin_up[0])
            if res.spin_down is not None:
                if spin_dn_arr is None:
                    spin_dn_arr = np.empty(energies.size, dtype=np.float64)
                spin_dn_arr[idx] = float(res.spin_down[0])
            if res.spin_polarization is not None:
                if spin_pol_arr is None:
                    spin_pol_arr = np.empty((3, energies.size), dtype=np.float64)
                spin_pol_arr[:, idx] = res.spin_polarization[:, 0]

    return EnergyScanResult(
        energies_ev=energies,
        theta_deg=float(theta_deg),
        phi_deg=float(phi_deg),
        direct_signal=direct,
        cross_section=cross,
        algorithm=algorithm_name,
        metadata=config.to_canonical_dict(),
        spin_up=spin_up_arr,
        spin_down=spin_dn_arr,
        spin_polarization=spin_pol_arr,
    )


def scan_stereogram(
    cluster: Cluster,
    config: PEDConfig,
    theta_max_deg: float = 70.0,
    dtheta_deg: float = 2.0,
    dphi_deg: float | None = None,
    *,
    equal_solid_angle: bool = True,
    initl: int = 2,
    ipotc: int | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    lmaxt_override: int | None = None,
) -> PEDResult:
    """Run a 2D hemisphere ``(theta, phi)`` stereographic PED scan."""
    from msspec.ped import run_ped_from_atoms

    if not (0.0 < theta_max_deg <= 90.0):
        raise ValueError("theta_max_deg must be in (0, 90]")
    if dtheta_deg <= 0.0:
        raise ValueError("dtheta_deg must be > 0")

    step_phi = dtheta_deg if dphi_deg is None else dphi_deg
    if step_phi <= 0.0:
        raise ValueError("dphi_deg must be > 0")

    n_rings = int(np.floor(theta_max_deg / dtheta_deg + 1e-9))
    thetas_grid = np.linspace(0.0, n_rings * dtheta_deg, n_rings + 1)
    th_list: list[float] = []
    ph_list: list[float] = []
    for th_val in thetas_grid:
        if th_val <= 1e-9:
            th_list.append(0.0)
            ph_list.append(0.0)
            continue
        if equal_solid_angle:
            n_phi = max(1, round((360.0 / dtheta_deg) * float(np.sin(np.deg2rad(th_val)))))
        else:
            n_phi = max(1, round(360.0 / step_phi))
        for ph_val in np.linspace(0.0, 360.0, n_phi, endpoint=False):
            th_list.append(float(th_val))
            ph_list.append(float(ph_val))

    return run_ped_from_atoms(
        cluster,
        config,
        np.asarray(th_list, dtype=np.float64),
        np.asarray(ph_list, dtype=np.float64),
        initl=initl,
        ipotc=ipotc,
        idwsph=idwsph,
        iatts=iatts,
        scan_is_theta=True,
        lmaxt_override=lmaxt_override,
    )


def run_ped_multi_emitter(
    clusters: Sequence[Cluster],
    weights: Sequence[float] | ArrayLike,
    config: PEDConfig,
    theta_deg: ArrayLike,
    phi_deg: ArrayLike,
    *,
    initl: int = 2,
    ipotc: int | None = None,
    idwsph: int = 0,
    iatts: int = 1,
    scan_is_theta: bool = True,
    lmaxt_override: int | None = None,
) -> PEDResult:
    """Compute a normalized weighted incoherent sum over inequivalent emitter clusters."""
    from msspec.ped import run_ped_from_atoms

    if len(clusters) == 0:
        raise ValueError("clusters cannot be empty")
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size != len(clusters):
        raise ValueError("weights must be a 1D sequence matching len(clusters)")
    if np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError("weights must be non-negative with positive sum")
    w_norm = w / float(np.sum(w))

    th = np.ascontiguousarray(theta_deg, dtype=np.float64)
    ph = np.ascontiguousarray(phi_deg, dtype=np.float64)
    if th.shape != ph.shape or th.ndim != 1 or th.size == 0:
        raise ValueError("theta_deg and phi_deg must be non-empty 1D arrays of matching length")
    direct_sum = np.zeros(th.size, dtype=np.float64)
    cross_sum = np.zeros(th.size, dtype=np.float64)
    spin_up_sum: NDArray[np.float64] | None = None
    spin_dn_sum: NDArray[np.float64] | None = None
    spin_pol_num: NDArray[np.float64] | None = None
    algorithm_name = (
        f"Dirac-{config.solver.algorithm.value}"
        if config.muffin_tin.relativistic_mode == "dirac"
        else config.solver.algorithm.value
    )

    for clu, wt in zip(clusters, w_norm, strict=True):
        if wt == 0.0:
            continue
        res = run_ped_from_atoms(
            clu,
            config,
            th,
            ph,
            initl=initl,
            ipotc=ipotc,
            idwsph=idwsph,
            iatts=iatts,
            scan_is_theta=scan_is_theta,
            lmaxt_override=lmaxt_override,
        )
        algorithm_name = res.algorithm
        direct_sum += float(wt) * res.direct_signal
        cross_sum += float(wt) * res.cross_section
        if res.spin_up is not None and res.spin_down is not None:
            if spin_up_sum is None:
                spin_up_sum = np.zeros(th.size, dtype=np.float64)
            if spin_dn_sum is None:
                spin_dn_sum = np.zeros(th.size, dtype=np.float64)
            spin_up_sum += float(wt) * res.spin_up
            spin_dn_sum += float(wt) * res.spin_down
            if res.spin_polarization is not None:
                if spin_pol_num is None:
                    spin_pol_num = np.zeros((3, th.size), dtype=np.float64)
                spin_pol_num += float(wt) * res.spin_polarization * (res.spin_up + res.spin_down)

    spin_pol_out: NDArray[np.float64] | None = None
    if spin_up_sum is not None and spin_dn_sum is not None and spin_pol_num is not None:
        tot_spin = spin_up_sum + spin_dn_sum
        with np.errstate(divide="ignore", invalid="ignore"):
            spin_pol_out = np.where(tot_spin > 1e-30, spin_pol_num / tot_spin, 0.0)

    meta = config.to_canonical_dict()
    meta["n_emitters"] = len(clusters)
    meta["emitter_weights"] = [float(x) for x in w_norm]
    return PEDResult(
        theta_deg=th.copy(),
        phi_deg=ph.copy(),
        energy_ev=config.kinetic_energy_ev,
        direct_signal=direct_sum,
        cross_section=cross_sum,
        algorithm=algorithm_name,
        metadata=meta,
        spin_up=spin_up_sum,
        spin_down=spin_dn_sum,
        spin_polarization=spin_pol_out,
    )
