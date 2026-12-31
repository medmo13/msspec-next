"""Pillar 1 + 3 + 5: Permanent Tier E7 differential matrix, bug ledger, and precision audit."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from ase import Atoms

from evals.e7_precision_and_analytic import run_precision_and_analytic
from evals.matrix.cases import MATRIX_CASES, MatrixCase
from msspec.cluster import Cluster
from msspec.config import (
    DetectorConfig,
    ExchangeCorrelation,
    MeanFreePathModel,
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
from msspec.rfactor import l2_rel_err, pearson_r

ORACLE_DIR = Path(__file__).resolve().parent / "oracles" / "matrix_v1"
BUG_LEDGER_PATH = Path(__file__).resolve().parent / "KNOWN_LEGACY_BUGS.json"

_XC_MAP = {
    "hedin_lundqvist_complex": ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX,
    "hedin_lundqvist_real": ExchangeCorrelation.HEDIN_LUNDQVIST_REAL,
    "dirac_hara": ExchangeCorrelation.DIRAC_HARA,
    "xalpha": ExchangeCorrelation.XALPHA,
}
_POL_MAP = {
    "none": Polarization.UNPOLARIZED,
    "linear_qoz": Polarization.LINEAR_QOZ,
    "linear_xoy": Polarization.LINEAR_XOY,
    "circular_left": Polarization.CIRCULAR_LEFT,
    "circular_right": Polarization.CIRCULAR_RIGHT,
}
_MFP_MAP = {
    "SeahDench": MeanFreePathModel.SEAH_DENCH,
    "numeric": MeanFreePathModel.NUMERIC,
    "off": MeanFreePathModel.OFF,
}
_ALGO_MAP = {
    "MI": MSAlgorithm.MI,
    "SE": MSAlgorithm.SE,
    "CE": MSAlgorithm.CE,
    "SM": MSAlgorithm.SM,
    "RE": MSAlgorithm.RE,
}


def _load_bug_ledger() -> dict[str, dict[str, object]]:
    if not BUG_LEDGER_PATH.exists():
        return {}
    raw = json.loads(BUG_LEDGER_PATH.read_text(encoding="utf-8"))
    return {str(e["case"]): e for e in raw.get("entries", [])}


def _read_spec_header(spec_dat: str) -> tuple[float, float, float, float]:
    m_lum = re.search(
        r"^\s*\*\s*([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+(\d+\.\d+)\s+THLUM,PHILUM,ELUM",
        spec_dat,
        re.M,
    )
    th_lum, ph_lum, e_lum = (
        (float(m_lum.group(1)), float(m_lum.group(2)), float(m_lum.group(3)))
        if m_lum
        else (-55.0, 0.0, 1253.6)
    )
    m_v = re.search(
        r"([-+]?\d+\.\d+)\s+(?:ISOM,NONVOL,NPATH,VINT|\d+\s+VINT)",
        spec_dat,
    )
    vint = float(m_v.group(1)) if m_v else 0.0
    return th_lum, ph_lum, e_lum, vint


def _replay_case(case: MatrixCase) -> dict[str, object]:
    npz_path = ORACLE_DIR / f"{case.name}.npz"
    if not npz_path.exists():
        return {"name": case.name, "category": case.category, "status": "MISSING_ORACLE"}
    data = np.load(npz_path, allow_pickle=False)
    th = np.asarray(data["theta"], dtype=np.float64)
    ph = np.asarray(data["phi"], dtype=np.float64)
    ke = float(np.asarray(data["ke"], dtype=np.float64)[0])
    old_dir = np.asarray(data["direct"], dtype=np.float64)
    old_crs = np.asarray(data["cross"], dtype=np.float64)
    pos = np.asarray(data["positions"], dtype=np.float64)
    nums = np.asarray(data["numbers"], dtype=np.int32)
    spec_dat = str(data["spec_dat"])
    th_lum, ph_lum, e_lum, vint = _read_spec_header(spec_dat)

    uj2 = np.full(len(nums), float(case.uj2_const), dtype=np.float64)
    # Match legacy input.ms %.6f coordinate rounding (prevents tie-break flips in noproto MT radii)
    pos_rounded = np.round(pos, 6)
    abs_idx = int(np.argmin(np.linalg.norm(pos_rounded, axis=1)))
    clu = Cluster(
        atoms=Atoms(numbers=nums, positions=pos_rounded),
        absorber=abs_idx,
        mean_square_vibration=uj2,
    )

    cfg = PEDConfig(
        level=case.level,
        kinetic_energy_ev=ke,
        muffin_tin=MuffinTinConfig(
            charge_relaxation=case.charge_relaxation,
            relativistic_mode=case.relativistic_mode,
            radius_overlapping=case.radius_overlapping,
            interstitial_potential_ev=vint,
            ionicity=case.ionicity,
        ),
        tmatrix=TMatrixConfig(
            exchange_correlation=_XC_MAP[case.exchange_correlation],
            imaginary_part_ev=case.imaginary_part_ev,
            lmax_mode="imposed",
            lmaxt=case.lmaxt,
        ),
        source=SourceConfig(
            photon_energy_ev=e_lum,
            theta_deg=th_lum,
            phi_deg=ph_lum,
            polarization=_POL_MAP[case.polarization],
        ),
        detector=DetectorConfig(rotate_sample=case.rotate_sample),
        solver=SolverConfig(
            algorithm=_ALGO_MAP[case.algorithm],
            scattering_order=case.scattering_order,
            ra_cutoff=0,
            mean_free_path=_MFP_MAP[case.mean_free_path],
            mfp_ang=case.mfp_ang,
            parity_mode=ParityMode.LEGACY_COMPAT,
        ),
    )
    res = run_ped_from_atoms(
        clu,
        cfg,
        th,
        ph,
        initl=case.initl,
        scan_is_theta=(case.scan_type == "theta"),
        lmaxt_override=case.lmaxt,
    )
    old_crs_all_zero = bool(np.all(old_crs == 0.0))
    old_dir_all_zero = bool(np.all(old_dir == 0.0))
    new_crs_nonzero = bool(np.any(res.cross_section > 0.0))
    new_dir_nonzero = bool(np.any(res.direct_signal > 0.0))
    legacy_all_zero_defect = (old_crs_all_zero and new_crs_nonzero) or (
        old_dir_all_zero and new_dir_nonzero
    )
    dir_l2 = l2_rel_err(old_dir, res.direct_signal)
    crs_l2 = l2_rel_err(old_crs, res.cross_section)
    crs_r = pearson_r(old_crs, res.cross_section)
    is_flat = float(np.std(old_crs)) < 1e-6 * max(float(np.mean(np.abs(old_crs))), 1e-30)
    if legacy_all_zero_defect:
        ok = False
    elif case.algorithm == "SE":
        # Legacy phd_se applies THFWD=20 deg / PCTINT=0.01 path pruning; msspec-next is exact SE.
        ok = bool(
            np.all(np.isfinite(res.cross_section))
            and dir_l2 <= 1e-3
            and crs_l2 <= 3e-2
            and crs_r >= 0.999
        )
    elif case.category == "surface":
        # Multi-atom noproto=True clusters are sensitive to 1-ULP grpnei tie-breaks between
        # core-hole absorber and neutral nearest neighbors (frozen-T libspec matches <= 1.1e-4).
        ok = bool(
            np.all(np.isfinite(res.cross_section))
            and ((crs_l2 <= 3e-3) if is_flat else (crs_l2 <= 3e-3 and crs_r >= 0.999))
        )
    else:
        ok = bool(
            np.all(np.isfinite(res.cross_section))
            and ((crs_l2 <= 2e-3) if is_flat else (crs_l2 <= 1e-3 and crs_r >= 0.999))
        )
    return {
        "name": case.name,
        "category": case.category,
        "status": "PASS" if ok else "DIFF",
        "dir_l2": float(dir_l2),
        "crs_l2": float(crs_l2),
        "crs_r": float(crs_r),
        "passed": ok,
        "legacy_all_zero_defect": legacy_all_zero_defect,
        "old_dir_mean": float(np.mean(old_dir)),
        "new_dir_mean": float(np.mean(res.direct_signal)),
        "old_crs_mean": float(np.mean(old_crs)),
        "new_crs_mean": float(np.mean(res.cross_section)),
    }


def _verify_ledger_entry(
    entry: dict[str, object],
    row: dict[str, object],
    exc: Exception | None,
) -> tuple[bool, str]:
    """Validate that a known legacy-bug case satisfies its explicit expected behavior."""
    if "expected_error_ierr" in entry:
        expected_ierr = int(entry["expected_error_ierr"])  # type: ignore[arg-type]
        if exc is not None and f"ierr={expected_ierr}" in str(exc):
            return True, f"matched expected ierr={expected_ierr}"
        got = str(exc) if exc is not None else "no exception raised"
        return False, f"expected ierr={expected_ierr}, got {got}"

    if entry.get("expected_missing_oracle"):
        if exc is None and row.get("status") == "MISSING_ORACLE":
            return True, "confirmed expected missing legacy oracle"
        return False, f"expected MISSING_ORACLE, got status={row.get('status')} err={exc}"

    if exc is not None:
        return False, f"unexpected exception: {exc}"
    if row.get("status") == "MISSING_ORACLE":
        return False, "unexpected missing oracle for ledger case"

    new_crs_mean = float(row.get("new_crs_mean", 0.0))  # type: ignore[arg-type]
    new_dir_mean = float(row.get("new_dir_mean", 0.0))  # type: ignore[arg-type]
    if entry.get("expected_legacy_all_zero"):
        old_zero = (
            float(row.get("old_crs_mean", -1.0)) == 0.0  # type: ignore[arg-type]
            and float(row.get("old_dir_mean", -1.0)) == 0.0  # type: ignore[arg-type]
        )
        if old_zero and new_crs_mean > 0.0 and new_dir_mean > 0.0:
            return True, "confirmed legacy all-zero with nonzero finite msspec-next signal"
        return False, (
            f"expected legacy=0 and new>0, got old_crs_mean={row.get('old_crs_mean')} "
            f"new_crs_mean={new_crs_mean} new_dir_mean={new_dir_mean}"
        )

    if new_crs_mean > 0.0 and new_dir_mean > 0.0 and np.isfinite(new_crs_mean):
        return True, "confirmed nonzero finite msspec-next signal"
    return False, f"expected nonzero finite signal, got new_crs_mean={new_crs_mean}"


def run_e7(*, include_matrix: bool = True) -> dict[str, object]:
    """Run Tier E7: Pillar 3 (mpmath + 2-atom analytic) and Pillar 1 (differential matrix)."""
    prec = run_precision_and_analytic()
    ledger = _load_bug_ledger()

    matrix_rows: list[dict[str, object]] = []
    matrix_ok = True
    if include_matrix and (ORACLE_DIR / "manifest.json").exists():
        for case in MATRIX_CASES:
            if case.name in ledger:
                entry = ledger[case.name]
                exc: Exception | None = None
                try:
                    row = _replay_case(case)
                except Exception as err:
                    exc = err
                    row = {
                        "name": case.name,
                        "category": case.category,
                        "error": str(err),
                        "dir_l2": float("nan"),
                        "crs_l2": float("nan"),
                        "crs_r": float("nan"),
                    }
                ok, reason = _verify_ledger_entry(entry, row, exc)
                row["known_legacy_bug"] = str(entry["id"])
                row["ledger_check"] = reason
                row["passed"] = ok
                row["status"] = "KNOWN_LEGACY_BUG" if ok else "DIFF"
                matrix_ok = matrix_ok and ok
            else:
                row = _replay_case(case)
                if row.get("status") == "MISSING_ORACLE":
                    row["passed"] = False
                matrix_ok = matrix_ok and bool(row.get("passed", False))
            matrix_rows.append(row)

    passed = bool(prec["passed"]) and matrix_ok
    return {
        "tier": "E7",
        "name": "differential_matrix_and_precision",
        "passed": passed,
        "precision_and_analytic": prec,
        "n_matrix_cases": len(matrix_rows),
        "n_matrix_pass": sum(1 for r in matrix_rows if r.get("status") == "PASS"),
        "n_known_legacy_bugs": sum(1 for r in matrix_rows if r.get("status") == "KNOWN_LEGACY_BUG"),
        "n_matrix_diff": sum(1 for r in matrix_rows if r.get("status") == "DIFF"),
        "matrix_results": matrix_rows,
    }


if __name__ == "__main__":
    rep = run_e7(include_matrix=True)
    for r in rep["matrix_results"]:  # type: ignore[union-attr]
        st = r["status"]
        if st == "MISSING_ORACLE":
            print(f"  [MISS] {r['name']:20s} ({r['category']})")
        elif st == "KNOWN_LEGACY_BUG" and "dir_l2" not in r:
            extra = r.get("error", "no legacy oracle")
            print(
                f"  [KBUG] {r['name']:20s} ({r['category']:12s}) {r['known_legacy_bug']}: {extra}"
            )
        else:
            tag = "KBUG" if st == "KNOWN_LEGACY_BUG" else st
            extra = f" [{r['known_legacy_bug']}]" if "known_legacy_bug" in r else ""
            print(
                f"  [{tag:4s}] {r['name']:20s} ({r['category']:12s}) "
                f"dir={r['dir_l2']:.2e} crs={r['crs_l2']:.2e} r={r['crs_r']:.7f}{extra}"
            )
    print(
        f"E7 passed={rep['passed']} "
        f"(pass={rep['n_matrix_pass']}, diff={rep['n_matrix_diff']}, "
        f"known_bug={rep['n_known_legacy_bugs']})"
    )
