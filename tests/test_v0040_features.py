"""Tests for v0.0.40: modular <650L Fortran splits and E9 5-dataset validation suite."""

from __future__ import annotations

from pathlib import Path

from evals.e9_experimental import run_e9

_ROOT = Path(__file__).resolve().parent.parent


def test_split_fortran_modules_under_650_lines() -> None:
    """All split phagen_atomic* and phagen_scatter_dirac* files stay strictly < 650 lines."""
    targets = list((_ROOT / "fortran" / "potential").glob("phagen_atomic*.f90")) + list(
        (_ROOT / "fortran" / "single_site").glob("phagen_scatter_dirac*.f90")
    )
    assert len(targets) == 10
    for path in targets:
        n_lines = len(path.read_text(encoding="utf-8").splitlines())
        assert n_lines < 650, f"{path.name} has {n_lines} lines (>= 650)"


def test_e9_experimental_suite_passes() -> None:
    """E9 5-dataset validation suite passes with SHA-256 provenance recorded."""
    res = run_e9()
    assert res["tier"] == "E9"
    assert len(res["datasets"]) == 5
    for ds in res["datasets"]:
        assert ds["passed"], f"E9 dataset failed: {ds}"
        assert "sha256_prefix" in ds
