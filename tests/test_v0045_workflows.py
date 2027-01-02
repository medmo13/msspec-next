"""Workflow schema and policy checks introduced in v0.0.45."""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def test_docs_workflow_uses_mike_and_ast_only() -> None:
    """docs.yml deploys versioned docs with mike via Node-24 actions and zero Fortran builds."""
    text = (_ROOT / ".github" / "workflows" / "docs.yml").read_text(encoding="utf-8")
    assert "mike deploy --push --update-aliases" in text
    assert "mike set-default --push latest" in text
    assert "contents: write" in text
    assert "pages: write" in text
    assert "id-token: write" in text
    assert "actions/checkout@v5" in text
    assert "actions/upload-pages-artifact@v5" in text
    assert "actions/deploy-pages@v5" in text
    assert "gfortran" not in text
    assert "cmake" not in text.lower()

    pyproject = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"mike>=2.1"' in pyproject


def test_publish_workflow_uses_oidc_trusted_publishing() -> None:
    """publish.yml uses manual dispatch, OIDC id-token: write, and testpypi/pypi selector."""
    text = (_ROOT / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch:" in text
    assert "testpypi" in text and "pypi" in text
    assert "id-token: write" in text
    assert "pypa/gh-action-pypi-publish@release/v1" in text
    assert "PYPI_API_TOKEN" not in text


def test_wheels_workflow_matrix_matches_approved_tier() -> None:
    """wheels.yml hard-gates manylinux_{x86_64,aarch64} & macos-15; win_amd64 best-effort."""
    text = (_ROOT / ".github" / "workflows" / "wheels.yml").read_text(encoding="utf-8")
    assert "manylinux_2_28" in (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "MACOSX_DEPLOYMENT_TARGET" in (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "macos-15" in text
    assert "macos-14" not in text
    assert "macos-15-intel" not in text
    assert "windows-latest" in text
    assert "experimental: true" in text
