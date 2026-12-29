"""Evaluation runner: executes E0, E1, E3, E4, E6 + oracle manifest and writes JSON report."""

from __future__ import annotations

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
from evals.oracle import verify_oracle_manifest


def main() -> int:
    results = [
        run_e0(),
        run_e1(),
        run_e2(),
        run_e3(),
        run_e4(),
        run_e5(),
        run_e6(),
    ]
    oracle_status = verify_oracle_manifest()
    all_passed = all(bool(r["passed"]) for r in results) and bool(oracle_status["passed"])

    report = {
        "version": msspec.__version__,
        "all_passed": all_passed,
        "oracles": oracle_status,
        "tiers": results,
    }

    report_dir = Path(__file__).resolve().parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"v{msspec.__version__}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"msspec-next v{msspec.__version__} evaluation summary:")
    for r in results:
        tag = "PASS" if r["passed"] else "FAIL"
        print(f"  [{tag}] {r['tier']} {r['name']}")
    otag = "PASS" if oracle_status["passed"] else "FAIL"
    print(f"  [{otag}] Oracles manifest ({oracle_status})")
    print(f"Report written to {report_path}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
