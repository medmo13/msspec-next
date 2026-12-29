"""E4: Full 20-material differential parity suite + high-lmax dynamic allocation proof."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
from ase import Atoms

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
    VibrationalConfig,
)
from msspec.ped import run_ped
from msspec.phagen_bridge import (
    RadialData,
    TMatrixData,
    load_cluster_clu,
    load_tmatrix_rad,
    load_tmatrix_tl,
)
from msspec.rfactor import l2_rel_err, pearson_r, r2

ORACLE_ROOT = Path(__file__).resolve().parents[2] / "rebuild_MI" / "old_lmax11"
CODATA_SENTINELS = {"MgO", "Cu", "Bi", "AlN"}


def _read_spec_params(spec_path: Path) -> tuple[str, float, float, float, float]:
    txt = spec_path.read_text(errors="replace")
    m_l = re.search(r"^\s*\*\s+(\d+[spdfSPDF])\s+.*LI,S-O,INITL", txt, re.M)
    level = m_l.group(1) if m_l else "2p"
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
    return level, th_lum, ph_lum, e_lum, vint


def _read_old_results(res_path: Path) -> np.ndarray:
    rows = [
        [float(x) for x in ln.split()[1:6]]
        for ln in res_path.read_text().splitlines()
        if len(ln.split()) == 6 and ln.split()[0] == "3"
    ]
    return np.asarray(rows, dtype=np.float64)


def _eval_high_lmax_dynamic() -> dict[str, object]:
    """Prove dynamic allocation works cleanly at lmax=25 (where static REXS segfaults)."""
    lmax = 25
    atoms = Atoms(
        symbols=["Mg", "O", "O", "O", "O"],
        positions=[
            [0.0, 0.0, 0.0],
            [2.1, 0.0, 0.0],
            [-2.1, 0.0, 0.0],
            [0.0, 2.1, 0.0],
            [0.0, -2.1, 0.0],
        ],
    )
    clu = Cluster(atoms=atoms, absorber=0, mean_square_vibration=np.zeros(5))
    atypes = np.ones(5, dtype=np.int32)
    ls = np.arange(lmax + 1, dtype=np.float64)
    tl_col = 0.35 * np.exp(-0.18 * ls) * (1.0 - 0.5j)
    tmat = TMatrixData(
        k_wave=17.76 + 0.01j,
        lmax_type=np.array([lmax], dtype=np.int32),
        tl=np.asfortranarray(tl_col[:, None], dtype=np.complex128),
        n_types=1,
        lmax_global=lmax,
    )
    rad = RadialData(regular=np.array([0.0046 + 0.0004j, 0.0043 - 0.00001j, 0.0j, 0.0j, 0.0j]))
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=1199.32,
        source=SourceConfig(photon_energy_ev=1253.6, theta_deg=-55.0, phi_deg=0.0),
        solver=SolverConfig(algorithm=MSAlgorithm.MI, parity_mode=ParityMode.CODATA),
    )
    th = np.array([0.0, 25.0, 50.0])
    ph = np.zeros_like(th)
    t0 = time.perf_counter()
    res = run_ped(clu, atypes, tmat, rad, cfg, th, ph, initl=2, ipotc=1, z_surf=0.0)
    dt = time.perf_counter() - t0
    ok = bool(np.all(np.isfinite(res.cross_section)) and np.all(res.cross_section > 0.0))
    return {"lmax": lmax, "n_atoms": 5, "elapsed_s": float(dt), "passed": ok}


def run_e4() -> dict[str, object]:
    """Run P3 differential parity against all 20 old MsSpec materials (lmax=11) + lmax=25 test."""
    mats = sorted(
        d.name
        for d in ORACLE_ROOT.iterdir()
        if d.is_dir() and (d / "calc/output/results.dat").exists()
    )
    if len(mats) != 20:
        return {
            "tier": "E4",
            "name": "materials_differential_parity",
            "passed": False,
            "reason": f"Expected 20 oracle folders in {ORACLE_ROOT}, found {len(mats)}",
        }

    legacy_rows: list[dict[str, object]] = []
    codata_rows: list[dict[str, object]] = []
    all_ok = True

    for mat in mats:
        base = ORACLE_ROOT / mat
        level, th_lum, ph_lum, e_lum, vint = _read_spec_params(base / "calc/input/spec.dat")
        clu, atypes = load_cluster_clu(base / "calc/output/cluster.clu", absorber_idx=0, uj2=0.0)
        tmat = load_tmatrix_tl(base / "calc/output/tmatrix.tl")
        rad = load_tmatrix_rad(base / "calc/output/tmatrix.rad")
        old = _read_old_results(base / "calc/output/results.dat")
        th, ph, ke = old[:, 0], old[:, 1], float(old[0, 2])
        old_dir, old_cross = old[:, 3], old[:, 4]
        z_surf = float(np.max(clu.atoms.positions[:, 2]))

        cfg_leg = PEDConfig(
            level=level,
            kinetic_energy_ev=ke,
            muffin_tin=MuffinTinConfig(interstitial_potential_ev=vint),
            source=SourceConfig(
                photon_energy_ev=e_lum,
                theta_deg=th_lum,
                phi_deg=ph_lum,
                polarization=Polarization.UNPOLARIZED,
            ),
            detector=DetectorConfig(rotate_sample=True),
            vibrations=VibrationalConfig(mode="debye_waller"),
            solver=SolverConfig(algorithm=MSAlgorithm.MI, parity_mode=ParityMode.LEGACY_COMPAT),
        )
        t0 = time.perf_counter()
        res_l = run_ped(clu, atypes, tmat, rad, cfg_leg, th, ph, initl=2, ipotc=1, z_surf=z_surf)
        dt = time.perf_counter() - t0
        dir_l2 = l2_rel_err(old_dir, res_l.direct_signal)
        crs_l2 = l2_rel_err(old_cross, res_l.cross_section)
        crs_corr = pearson_r(old_cross, res_l.cross_section)
        r2_val = r2(old_cross, res_l.cross_section)
        ok_l = bool(dir_l2 <= 2e-5 and crs_l2 <= 2e-5 and crs_corr >= 0.999999 and r2_val <= 1e-9)
        all_ok = all_ok and ok_l
        legacy_rows.append(
            {
                "material": mat,
                "n_atoms": len(clu),
                "level": level,
                "energy_ev": ke,
                "dir_l2": float(dir_l2),
                "crs_l2": float(crs_l2),
                "crs_corr": float(crs_corr),
                "r2": float(r2_val),
                "elapsed_s": float(dt),
                "passed": ok_l,
            }
        )

        if mat in CODATA_SENTINELS:
            cfg_co = PEDConfig(
                level=level,
                kinetic_energy_ev=ke,
                muffin_tin=cfg_leg.muffin_tin,
                source=cfg_leg.source,
                detector=cfg_leg.detector,
                vibrations=cfg_leg.vibrations,
                solver=SolverConfig(algorithm=MSAlgorithm.MI, parity_mode=ParityMode.CODATA),
            )
            res_c = run_ped(clu, atypes, tmat, rad, cfg_co, th, ph, initl=2, ipotc=1, z_surf=z_surf)
            c_l2 = l2_rel_err(old_cross, res_c.cross_section)
            c_corr = pearson_r(old_cross, res_c.cross_section)
            ok_c = bool(c_l2 <= 5e-4 and c_corr >= 0.99999)
            all_ok = all_ok and ok_c
            codata_rows.append(
                {
                    "material": mat,
                    "crs_l2": float(c_l2),
                    "crs_corr": float(c_corr),
                    "passed": ok_c,
                }
            )

    high_lmax = _eval_high_lmax_dynamic()
    all_ok = all_ok and bool(high_lmax["passed"])

    return {
        "tier": "E4",
        "name": "materials_differential_parity",
        "passed": all_ok,
        "n_materials": len(legacy_rows),
        "max_legacy_dir_l2": max(float(r["dir_l2"]) for r in legacy_rows),
        "max_legacy_crs_l2": max(float(r["crs_l2"]) for r in legacy_rows),
        "min_legacy_corr": min(float(r["crs_corr"]) for r in legacy_rows),
        "high_lmax_dynamic": high_lmax,
        "codata_sentinels": codata_rows,
        "legacy_results": legacy_rows,
    }
