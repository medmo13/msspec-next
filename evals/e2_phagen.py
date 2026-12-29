"""E2: Pure F2008+ radial phase-shift kernel, packaged msspec-phagen oracle, and B7 NaN check."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from msspec._capi import find_phagen_executable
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
from msspec.phagen import solve_radial_phase_shifts
from msspec.phagen_bridge import load_cluster_clu, load_tmatrix_rad, load_tmatrix_tl
from msspec.rfactor import l2_rel_err, pearson_r

ORACLE_ROOT = Path(__file__).resolve().parents[2] / "rebuild_MI" / "old_lmax11"


def _eval_f2008_radial_solver() -> dict[str, object]:
    nr = 2000
    r_mt = 2.5
    r_mesh = np.linspace(r_mt / nr, r_mt, nr)
    e_kin_ry = 4.0
    k = np.sqrt(e_kin_ry)
    lmax = 15

    # 1) Zero potential: delta_l == 0, t_l == 0
    v_zero = np.zeros_like(r_mesh)
    d0, t0 = solve_radial_phase_shifts(r_mesh, v_zero, e_kin_ry, lmax)
    zero_err = float(max(np.max(np.abs(d0)), np.max(np.abs(t0))))

    # 2) Attractive square well V = -V0: exact analytic matching + optical theorem
    v0 = 3.0
    v_well = np.full_like(r_mesh, -v0)
    dw, tw = solve_radial_phase_shifts(r_mesh, v_well, e_kin_ry, lmax)
    # Optical theorem: Im(-k * t_l) == |-k * t_l|^2 for real potential
    kt = -k * tw
    opt_err = float(np.max(np.abs(np.imag(kt) - np.abs(kt) ** 2)))

    # Analytic phase shift for square well V(r) = -V0 for r < R:
    # tan(delta_l) = (k*j_l'(kR)*j_l(qR) - q*j_l(kR)*j_l'(qR)) /
    #                (k*y_l'(kR)*j_l(qR) - q*y_l(kR)*j_l'(qR))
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
    # Compare modulo pi via sin(delta_num - delta_exact)
    analytic_err = float(np.max(np.abs(np.sin(dw - delta_exact))))

    passed = bool(zero_err <= 1e-10 and opt_err <= 1e-12 and analytic_err <= 1e-5)
    return {
        "zero_potential_max_err": zero_err,
        "optical_theorem_max_err": opt_err,
        "square_well_analytic_err": analytic_err,
        "passed": passed,
    }


def _eval_phagen_oracle_materials() -> tuple[list[dict[str, object]], bool]:
    exe = find_phagen_executable()
    if not exe.exists():
        return [], False

    rows: list[dict[str, object]] = []
    all_ok = True
    for mat in ("MgO", "Cu", "Ag", "Al"):
        base = ORACLE_ROOT / mat
        inp_src = base / "calc/input/input.ms"
        tl_ref = load_tmatrix_tl(base / "calc/output/tmatrix.tl")
        rad_ref = load_tmatrix_rad(base / "calc/output/tmatrix.rad")

        root = Path(tempfile.mkdtemp(prefix=f"e2_phagen_{mat}_"))
        inp_dir = root / "input"
        out_dir = root / "output"
        try:
            inp_dir.mkdir(parents=True, exist_ok=True)
            for sub in ("div", "div/wf", "clus", "tl", "rad", "plot"):
                (out_dir / sub).mkdir(parents=True, exist_ok=True)
            inp_dst = inp_dir / "input.ms"
            shutil.copy2(inp_src, inp_dst)
            proc = subprocess.run(
                [str(exe)],
                cwd=out_dir,
                stdin=inp_dst.open("r", encoding="utf-8"),
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if proc.returncode != 0:
                rows.append({"material": mat, "passed": False, "exit_code": proc.returncode})
                all_ok = False
                continue

            tl_got = load_tmatrix_tl(out_dir / "fort.35")
            rad_got = load_tmatrix_rad(out_dir / "fort.55")
            tl_err = float(
                np.linalg.norm(tl_got.tl - tl_ref.tl) / max(np.linalg.norm(tl_ref.tl), 1e-30)
            )
            rad_err = float(
                np.linalg.norm(rad_got.regular - rad_ref.regular)
                / max(np.linalg.norm(rad_ref.regular), 1e-30)
            )

            # B7 guard check: phases-so.dat and tl-so.dat must contain zero NaNs
            b7_nan_free = True
            for fname in ("div/phases-so.dat", "div/tl-so.dat"):
                fpath = out_dir / fname
                if fpath.exists() and "nan" in fpath.read_text(errors="replace").lower():
                    b7_nan_free = False

            ok = bool(tl_err <= 1e-6 and rad_err <= 1e-6 and b7_nan_free)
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
        finally:
            shutil.rmtree(root, ignore_errors=True)
    return rows, all_ok


def _eval_end_to_end_mgo() -> dict[str, object]:
    """Full zero-legacy-binary pipeline: Cluster -> msspec-phagen -> libspec -> PEDResult."""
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
    """Run all E2 phagen, F2008 radial solver, B7 NaN-free, and end-to-end checks."""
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
