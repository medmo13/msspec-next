"""E2: Pure F2008+ radial phase-shift kernel, in-memory phagen oracles, and end-to-end PED."""

from __future__ import annotations

import re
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
from msspec.phagen_bridge import load_tmatrix_rad, load_tmatrix_tl
from msspec.rfactor import l2_rel_err, pearson_r

ORACLE_ROOT = Path(__file__).resolve().parents[2] / "rebuild_MI" / "old_lmax11"

_ORACLE_LEVELS = {
    "MgO": "2p1/2",
    "Cu": "2p3/2",
    "Ag": "3d3/2",
    "Al": "2p1/2",
}

_EDGE_TO_LEVEL = {
    "k": "1s",
    "l1": "2s",
    "l2": "2p1/2",
    "l3": "2p3/2",
    "m1": "3s",
    "m2": "3p1/2",
    "m3": "3p3/2",
    "m4": "3d3/2",
    "m5": "3d5/2",
    "n6": "4f5/2",
    "n7": "4f7/2",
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


def _read_spec_geometry(spec_path: Path) -> tuple[float, float, float, float]:
    txt = spec_path.read_text(encoding="utf-8", errors="replace")
    m_lum = re.search(
        r"^\s*\*\s*([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+(\d+\.\d+)\s+THLUM,PHILUM,ELUM",
        txt,
        re.M,
    )
    th_lum, ph_lum, e_lum = (
        (float(m_lum.group(1)), float(m_lum.group(2)), float(m_lum.group(3)))
        if m_lum
        else (-55.0, 0.0, 1253.6)
    )
    m_v = re.search(r"([-+]?\d+\.\d+)\s+\d+\s+VINT", txt)
    vint = float(m_v.group(1)) if m_v else 0.0
    return th_lum, ph_lum, e_lum, vint


def _load_tl_sr_ref(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    nat = int(lines[0].split()[0])
    lmax_t: list[int] = []
    idx = 1
    while len(lmax_t) < nat:
        lmax_t.extend(int(x) for x in lines[idx].split())
        idx += 1
    tl = np.zeros((max(lmax_t) + 1, nat), dtype=np.complex128)
    for a in range(nat):
        idx += 1
        for l_idx in range(lmax_t[a] + 1):
            parts = lines[idx].split()
            tl[l_idx, a] = complex(float(parts[2]), -float(parts[3]))
            idx += 1
    return tl


def _eval_sr_mgo() -> dict[str, object]:
    base = ORACLE_ROOT / "MgO"
    clu = _load_input_ms_cluster(base / "calc/input/input.ms")
    old_line = next(
        ln
        for ln in (base / "calc/output/results.dat").read_text().splitlines()
        if len(ln.split()) == 6 and ln.split()[0] == "3"
    )
    ke_ev = float(old_line.split()[3])
    cfg_sr = PEDConfig(
        level="2p1/2",
        kinetic_energy_ev=ke_ev,
        muffin_tin=MuffinTinConfig(relativistic_mode="scalar_relativistic"),
        tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=11),
        solver=SolverConfig(algorithm=MSAlgorithm.MI, parity_mode=ParityMode.LEGACY_COMPAT),
    )
    bundle = compute_potential_and_tmatrix(clu, cfg_sr, lmaxt_override=11)
    tl_sr_ref = _load_tl_sr_ref(base / "calc/output/div/tl-sr.dat")
    tl_err = float(
        np.linalg.norm(bundle.tmatrix.tl - tl_sr_ref) / max(np.linalg.norm(tl_sr_ref), 1e-30)
    )
    return {
        "material": "MgO",
        "tl_sr_l2_rel_err": tl_err,
        "passed": bool(tl_err <= 1e-5 and np.all(np.isfinite(bundle.tmatrix.tl))),
    }


def _eval_end_to_end_all_20() -> tuple[list[dict[str, object]], dict[str, object], bool]:
    """Full pure F2008+ in-memory pipeline across all 20 oracle materials."""
    mats = sorted(
        d.name
        for d in ORACLE_ROOT.iterdir()
        if d.is_dir() and (d / "calc/output/results.dat").exists()
    )
    rows: list[dict[str, object]] = []
    all_ok = len(mats) == 20
    for mat in mats:
        base = ORACLE_ROOT / mat
        txt_in = (base / "calc/input/input.ms").read_text(encoding="utf-8", errors="replace")
        m_edge = re.search(r"edge='([^']+)'", txt_in)
        edge = m_edge.group(1).strip().lower() if m_edge else "l2"
        level = _EDGE_TO_LEVEL[edge]
        th_lum, ph_lum, e_lum, vint = _read_spec_geometry(base / "calc/input/spec.dat")
        clu = _load_input_ms_cluster(base / "calc/input/input.ms")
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
            level=level,
            kinetic_energy_ev=ke,
            muffin_tin=MuffinTinConfig(interstitial_potential_ev=vint),
            tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=11),
            source=SourceConfig(
                photon_energy_ev=e_lum,
                theta_deg=th_lum,
                phi_deg=ph_lum,
                polarization=Polarization.UNPOLARIZED,
            ),
            detector=DetectorConfig(rotate_sample=True),
            solver=SolverConfig(algorithm=MSAlgorithm.MI, parity_mode=ParityMode.LEGACY_COMPAT),
        )
        bundle = compute_potential_and_tmatrix(clu, cfg, lmaxt_override=11)
        tl_ref = load_tmatrix_tl(base / "calc/output/tmatrix.tl")
        rad_ref = load_tmatrix_rad(base / "calc/output/tmatrix.rad")
        tl_err = float(
            np.linalg.norm(bundle.tmatrix.tl - tl_ref.tl) / max(np.linalg.norm(tl_ref.tl), 1e-30)
        )
        rad_err = float(
            np.linalg.norm(bundle.radial.regular - rad_ref.regular)
            / max(np.linalg.norm(rad_ref.regular), 1e-30)
        )
        res = run_ped_from_atoms(clu, cfg, th, ph, lmaxt_override=11)
        crs_l2 = l2_rel_err(old_cross, res.cross_section)
        crs_corr = pearson_r(old_cross, res.cross_section)
        ok = bool(tl_err <= 1e-5 and rad_err <= 1e-4 and crs_corr >= 0.99999 and crs_l2 <= 5e-4)
        all_ok = all_ok and ok
        rows.append(
            {
                "material": mat,
                "level": level,
                "tl_l2_rel_err": tl_err,
                "rad_l2_rel_err": rad_err,
                "crs_l2": float(crs_l2),
                "crs_corr": float(crs_corr),
                "passed": ok,
            }
        )

    summary = {
        "n_materials": len(rows),
        "max_tl_l2_rel_err": max(float(r["tl_l2_rel_err"]) for r in rows) if rows else -1.0,  # type: ignore[arg-type]
        "max_rad_l2_rel_err": max(float(r["rad_l2_rel_err"]) for r in rows) if rows else -1.0,  # type: ignore[arg-type]
        "max_crs_l2": max(float(r["crs_l2"]) for r in rows) if rows else -1.0,  # type: ignore[arg-type]
        "min_crs_corr": min(float(r["crs_corr"]) for r in rows) if rows else -1.0,  # type: ignore[arg-type]
        "passed": all_ok,
    }
    return rows, summary, all_ok


def run_e2() -> dict[str, object]:
    """Run all E2 pure F2008+ radial solver, SR, 4-oracle, and 20-material e2e checks."""
    f90_radial = _eval_f2008_radial_solver()
    mat_rows, mats_ok = _eval_phagen_oracle_materials()
    sr_mgo = _eval_sr_mgo()
    e2e_rows, e2e_summary, e2e_ok = _eval_end_to_end_all_20()
    passed = bool(f90_radial["passed"]) and mats_ok and bool(sr_mgo["passed"]) and e2e_ok
    return {
        "tier": "E2",
        "name": "phagen_and_end_to_end",
        "passed": passed,
        "f2008_radial_solver": f90_radial,
        "phagen_oracles": mat_rows,
        "scalar_relativistic_mgo": sr_mgo,
        "end_to_end_all_20": e2e_summary,
        "end_to_end_materials": e2e_rows,
    }
