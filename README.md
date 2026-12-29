# msspec-next

Modern Fortran 2008+ and Python/ASE multiple-scattering electron spectroscopy engine (`v0.0.1`).

## Key Design Principles

- **Clean-room Fortran 2008+ (`libmsspec_spec.so`)** with `ISO_C_BINDING`, `cffi` ABI mode, zero `STOP`, zero static BSS bloat, and strict IEEE-754 flags (`-ffp-contract=off -fno-fast-math`).
- **Typed Python/ASE interface** with frozen dataclasses (`msspec.config`), zero ASE monkey-patching (`msspec.cluster`), exact finite-cluster `seteqs_cluster()`, vectorized R-factors (`msspec.rfactor`), and an isolated `phagen` subprocess bridge (`msspec.phagen_bridge`).
- **Evaluation-gated development** (`evals/`): `E0` input-equivalence schema gate, `E1` high-precision math kernel evals (`L <= 60`), frozen 20-material oracle snapshots (`evals/oracles/`), and `E6` engineering gates (`version < 0.1.0`, static BSS `< 10 MB`, zero Fortran `STOP` symbols).

## Development Quickstart

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev,plot,docs]"
.venv/bin/ruff check src tests evals
.venv/bin/pyright
.venv/bin/pytest
.venv/bin/python -m evals.runner
.venv/bin/mkdocs build --strict
```

## Versioning

Starts at `v0.0.1` and stays in `0.0.x` until explicitly approved for `0.1.0`.
