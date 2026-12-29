# msspec-next

Modern Fortran 2008+ and Python/ASE multiple-scattering electron spectroscopy engine (`v0.0.5`).

## Key Capabilities

- **Clean-room Fortran 2008+ core (`libmsspec_spec.so`)** with `ISO_C_BINDING`, `cffi` ABI mode, zero `STOP` statements, zero static BSS bloat (`8 B`), OpenMP propagator loops, and strict IEEE-754 flags (`-ffp-contract=off -fno-fast-math`).
- **All five PED multiple-scattering solvers**: matrix inversion (`MI`), Sherman–Morrison (`SM`), unified series/renormalized expansion (`SE`/`RE` with renormalization modes `0..5`), and general recursive Möbius cluster expansion (`CE`).
- **Packaged potential & phase-shift engine (`msspec-phagen`)** with B7 divide-by-zero fixes and system OpenBLAS, plus a pure Fortran 2008+ Numerov radial Schrödinger kernel (`msspec.phagen.solve_radial_phase_shifts`).
- **Spectral radius (`EIG`), vectorized reliability factors (`RFACTOR`), and parallel sweeps (`msspec.sweep`)** with automatic single-thread BLAS/OpenMP worker guards.
- **Typed Python/ASE layer** with frozen configuration dataclasses (`msspec.config`), zero ASE monkey-patching (`msspec.cluster`), exact finite-cluster `seteqs_cluster()`, HDF5 result persistence, and true stereographic (`r = tan(θ/2)`) plotting (`msspec.results`).

## Verified Evaluation Summary (`v0.0.5`)

| Tier | Scope | Key Result |
|---|---|---|
| `E0` | Input equivalence schema | 0 round-trip diffs; `VINT` mismatch caught |
| `E1` | Math kernels (`L ≤ 60`) | `Y_lm` rel `3.7e-14`; `h_l^(1)` `5.0e-14`; Wigner-d `2.4e-15`; Gaunt `2.8e-15` |
| `E2` | `phagen` + end-to-end `Atoms → PED` | Numerov zero-V `9.9e-12`, optical thm `4.4e-16`; 4 oracles `0.0` rel err; MgO e2e `5.2e-6` |
| `E3` | Physics invariants & solver parity | `0-ULP` determinism; `MI↔SM`/`SE`/`CE` `≤ 2.4e-15`; `RE↔MI` `≤ 8.8e-14`; `C4` `2.8e-16` |
| `E4` | 20-material differential parity (`lmax=11`) | All 20 PASS: max dir `4.0e-6`, max cross `6.8e-6`, min `r = 0.9999999997`; `lmax=25` dynamic OK |
| `E5` | Performance & memory | Static BSS `8 B`; 100× RSS growth `0.0 MB`; MgO (23 at) `1.8 s`, AlN (37 at) `6.3 s` (`E4`) |
| `E6` | Engineering gates | `version = 0.0.5 < 0.1.0`; zero Fortran `STOP` symbols |

## Quickstart

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev,plot,docs]"
.venv/bin/ruff check src tests evals
.venv/bin/pyright
.venv/bin/pytest
OMP_NUM_THREADS=1 .venv/bin/python -m evals.runner
.venv/bin/mkdocs build --strict
```

See [docs/tutorial.md](docs/tutorial.md) for a complete worked example (`Atoms → Cluster → run_ped_from_atoms → HDF5/plot`, `EIG`, `RFACTOR`, and `run_sweep`).

## Versioning

Starts at `v0.0.1` and stays in `0.0.x` until explicitly approved for `0.1.0`.
