"""Evaluation runner: executes E0-E8 + oracle manifest and writes JSON report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import msspec
from evals.e0_schema import run_e0
from evals.e1_math import run_e1
from evals.e2_phagen import run_e2
from evals.e3_invariants import run_e3
from evals.e4_materials import run_e4
from evals.e5_perf_mem import run_e5
from evals.e6_engineering import run_e6
from evals.e7_differential_matrix import run_e7
from evals.e8_dirac_spin_orbit import run_e8
from evals.e9_experimental import run_e9
from evals.oracle import verify_oracle_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run msspec-next evaluation tiers E0-E9.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--fast",
        action="store_true",
        help=(
            "Run self-contained tiers (E0, E1, E3, E5, E6, E7-precision, E8) "
            "without legacy oracles."
        ),
    )
    mode.add_argument(
        "--full",
        action="store_true",
        help="Run all tiers E0-E8 including 20-material and 37-case differential matrix (default).",
    )
    args = parser.parse_args(argv)
    fast = bool(args.fast)

    if fast:
        results = [
            run_e0(),
            run_e1(),
            run_e3(),
            run_e5(),
            run_e6(),
            run_e7(include_matrix=False),
            run_e8(),
        ]
        oracle_status: dict[str, object] = {"passed": True, "skipped": True}
    else:
        results = [
            run_e0(),
            run_e1(),
            run_e2(),
            run_e3(),
            run_e4(),
            run_e5(),
            run_e6(),
            run_e7(include_matrix=True),
            run_e8(),
            run_e9(),
        ]
        oracle_status = verify_oracle_manifest()

    all_passed = all(bool(r["passed"]) for r in results) and bool(oracle_status["passed"])

    report = {
        "version": msspec.__version__,
        "mode": "fast" if fast else "full",
        "all_passed": all_passed,
        "oracles": oracle_status,
        "tiers": results,
    }

    report_dir = Path(__file__).resolve().parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"v{msspec.__version__}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"msspec-next v{msspec.__version__} evaluation summary ({report['mode']}):")
    for r in results:
        tag = "PASS" if r["passed"] else "FAIL"
        print(f"  [{tag}] {r['tier']} {r['name']}")
    if not fast:
        otag = "PASS" if oracle_status["passed"] else "FAIL"
        print(f"  [{otag}] Oracles manifest ({oracle_status})")
    print(f"Report written to {report_path}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
