"""E2: Pure F2008+ radial phase-shift kernel, in-memory phagen oracles, and end-to-end PED."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ase import Atoms
from scipy.special import spherical_jn, spherical_yn

from msspec.cluster import Cluster
from msspec.config import (
    DetectorConfig,
    MSAlgorithm,
    MuffinTinConfig,
    ParityMode,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
    TMatrixConfig,
)
from msspec.ped import run_ped_from_atoms
from msspec.phagen import compute_potential_and_tmatrix, solve_radial_phase_shifts
from msspec.phagen_bridge import load_cluster_clu, load_tmatrix_rad, load_tmatrix_tl
from msspec.rfactor import l2_rel_err, pearson_r

ORACLE_ROOT = Path(__file__).resolve().parents[2] / "rebuild_MI" / "old_lmax11"

_ORACLE_LEVELS = {
    "MgO": "2p1/2",
    "Cu": "2p3/2",
    "Ag": "3d3/2",
    "Al": "2p1/2",
}


def _eval_f2008_radial_solver() -> dict[str, object]:
    nr = 2000
    r_mt = 2.5
    r_mesh = np.linspace(r_mt / nr, r_mt, nr)
    e_kin_ry = 4.0
    k = np.sqrt(e_kin_ry)
    lmax = 15

    v_zero = np.zeros_like(r_mesh)
    d0, t0 = solve_radial_phase_shifts(r_mesh, v_zero, e_kin_ry, lmax)
    zero_err = float(max(np.max(np.abs(d0)), np.max(np.abs(t0))))

    v0 = 3.0
    v_well = np.full_like(r_mesh, -v0)
    dw, tw = solve_radial_phase_shifts(r_mesh, v_well, e_kin_ry, lmax)
    kt = -k * tw
    opt_err = float(np.max(np.abs(np.imag(kt) - np.abs(kt) ** 2)))

    q = np.sqrt(e_kin_ry + v0)
    ls = np.arange(lmax + 1)
    jl_k = spherical_jn(ls, k * r_mt)
    djl_k = spherical_jn(ls, k * r_mt, derivative=True)
    yl_k = spherical_yn(ls, k * r_mt)
    dyl_k = spherical_yn(ls, k * r_mt, derivative=True)
    jl_q = spherical_jn(ls, q * r_mt)
    djl_q = spherical_jn(ls, q * r_mt, derivative=True)
    num = k * djl_k * jl_q - q * jl_k * djl_q
    den = k * dyl_k * jl_q - q * yl_k * djl_q
    delta_exact = np.arctan2(num, den)
    analytic_err = float(np.max(np.abs(np.sin(dw - delta_exact))))

    passed = bool(zero_err <= 1e-10 and opt_err <= 1e-12 and analytic_err <= 1e-5)
    return {
        "zero_potential_max_err": zero_err,
        "optical_theorem_max_err": opt_err,
        "square_well_analytic_err": analytic_err,
        "passed": passed,
    }


def _load_input_ms_cluster(input_ms: Path) -> Cluster:
    lines = input_ms.read_text(encoding="utf-8", errors="replace").splitlines()
    start = next(i for i, ln in enumerate(lines) if "Computes the T-matrix" in ln) + 1
    syms: list[str] = []
    pos: list[list[float]] = []
    for ln in lines[start:]:
        parts = ln.split()
        if not parts:
            continue
        if parts[0] == "-1":
            break
        syms.append(parts[0])
        pos.append([float(parts[2]), float(parts[3]), float(parts[4])])
    return Cluster(atoms=Atoms(symbols=syms, positions=pos), absorber=0)


def _eval_phagen_oracle_materials() -> tuple[list[dict[str, object]], bool]:
    rows: list[dict[str, object]] = []
    all_ok = True
    for mat in ("MgO", "Cu", "Ag", "Al"):
        base = ORACLE_ROOT / mat
        clu = _load_input_ms_cluster(base / "calc/input/input.ms")
        tl_ref = load_tmatrix_tl(base / "calc/output/tmatrix.tl")
        rad_ref = load_tmatrix_rad(base / "calc/output/tmatrix.rad")
        old_line = next(
            ln
            for ln in (base / "calc/output/results.dat").read_text().splitlines()
            if len(ln.split()) == 6 and ln.split()[0] == "3"
        )
        ke_ev = float(old_line.split()[3])

        cfg = PEDConfig(
            level=_ORACLE_LEVELS[mat],
            kinetic_energy_ev=ke_ev,
            tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=11),
            solver=SolverConfig(algorithm=MSAlgorithm.MI, parity_mode=ParityMode.LEGACY_COMPAT),
        )
        bundle = compute_potential_and_tmatrix(clu, cfg, noproto=True, lmaxt_override=11)

        tl_err = float(
            np.linalg.norm(bundle.tmatrix.tl - tl_ref.tl) / max(np.linalg.norm(tl_ref.tl), 1e-30)
        )
        rad_err = float(
            np.linalg.norm(bundle.radial.regular - rad_ref.regular)
            / max(np.linalg.norm(rad_ref.regular), 1e-30)
        )
        b7_nan_free = bool(
            np.all(np.isfinite(bundle.tmatrix.tl)) and np.all(np.isfinite(bundle.radial.regular))
        )
        ok = bool(tl_err <= 1e-5 and rad_err <= 1e-5 and b7_nan_free)
        all_ok = all_ok and ok
        rows.append(
            {
                "material": mat,
                "tl_l2_rel_err": tl_err,
                "rad_l2_rel_err": rad_err,
                "b7_nan_free": b7_nan_free,
                "passed": ok,
            }
        )
    return rows, all_ok


def _eval_end_to_end_mgo() -> dict[str, object]:
    """Full pure F2008+ in-memory pipeline: Cluster -> libmsspec_spec -> PEDResult."""
    base = ORACLE_ROOT / "MgO"
    clu, _ = load_cluster_clu(base / "calc/output/cluster.clu", absorber_idx=0, uj2=0.0)
    old = np.asarray(
        [
            [float(x) for x in ln.split()[1:6]]
            for ln in (base / "calc/output/results.dat").read_text().splitlines()
            if len(ln.split()) == 6 and ln.split()[0] == "3"
        ],
        dtype=np.float64,
    )
    th, ph, ke = old[:, 0], old[:, 1], float(old[0, 2])
    old_cross = old[:, 4]

    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=ke,
        muffin_tin=MuffinTinConfig(interstitial_potential_ev=0.0),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=11),
        source=SourceConfig(
            photon_energy_ev=1253.6,
            theta_deg=-55.0,
            phi_deg=0.0,
            polarization=Polarization.UNPOLARIZED,
        ),
        detector=DetectorConfig(rotate_sample=True),
        solver=SolverConfig(algorithm=MSAlgorithm.MI, parity_mode=ParityMode.LEGACY_COMPAT),
    )
    res = run_ped_from_atoms(clu, cfg, th, ph, lmaxt_override=11)
    crs_l2 = l2_rel_err(old_cross, res.cross_section)
    crs_corr = pearson_r(old_cross, res.cross_section)
    ok = bool(crs_corr >= 0.99999 and crs_l2 <= 5e-4)
    return {
        "material": "MgO",
        "crs_l2": float(crs_l2),
        "crs_corr": float(crs_corr),
        "passed": ok,
    }


def run_e2() -> dict[str, object]:
    """Run all E2 pure F2008+ radial solver, in-memory phagen oracle, and end-to-end checks."""
    f90_radial = _eval_f2008_radial_solver()
    mat_rows, mats_ok = _eval_phagen_oracle_materials()
    e2e = _eval_end_to_end_mgo()
    passed = bool(f90_radial["passed"]) and mats_ok and bool(e2e["passed"])
    return {
        "tier": "E2",
        "name": "phagen_and_end_to_end",
        "passed": passed,
        "f2008_radial_solver": f90_radial,
        "phagen_oracles": mat_rows,
        "end_to_end_mgo": e2e,
    }
