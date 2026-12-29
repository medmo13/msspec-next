# msspec-next (`v0.0.5`)

Modern Fortran 2008+ and Python/ASE engine for multiple-scattering electron spectroscopy
(`PED`/`XPD`/`PhD`, `EIG`, `RFACTOR`, `phagen`), built around:

- **Zero global mutable state** and **100% `ALLOCATABLE`** runtime-sized Fortran modules (`8 B` static BSS).
- **Zero Fortran `STOP` calls**; every C ABI call returns an explicit `int32` status code.
- **Deterministic IEEE-754 builds** (`-ffp-contract=off -fno-fast-math`) paired with `cffi` ABI mode.
- **All five MS solvers**: `MI`, `SM`, `SE`, `RE` (renormalization modes `0..5`), and general recursive Möbius `CE`.
- **Packaged `msspec-phagen` + pure F2008+ Numerov radial kernel** with end-to-end `Cluster → PEDResult` execution.
- **Typed Python/ASE layer** with zero ASE monkey-patching, frozen configuration dataclasses, HDF5 I/O, and parallel `run_sweep`.
- **Seven-tier evaluation harness (`E0–E6`)** covering schema, math kernels, `phagen` + end-to-end, physics invariants, 20-material differential parity, performance/memory, and engineering gates.

## Architecture Overview

| Layer | Location | Role |
|---|---|---|
| Common Fortran | `fortran/common/` | `spec_kinds`, `spec_constants`, `spec_error`, `spec_math` |
| Solver Fortran | `fortran/spec/` | Propagator (OpenMP), `MI`, `SM`, `SE`/`RE`, `CE`, `EIG`, `PED` |
| Potential/Scattering | `fortran/phagen/` | Pure F2008+ Numerov kernel + isolated `msspec-phagen` |
| C ABI | `fortran/c_api/`, `include/msspec_capi.h` | Split-complex `ISO_C_BINDING` ABI for `cffi` |
| Python API | `src/msspec/` | `cluster`, `config`, `data`, `math`, `phagen`, `ped`, `eig`, `rfactor`, `results`, `sweep` |
| Evaluation Suite | `evals/` | `E0–E6` gates + 20 frozen material oracles + parity audit plot |

!!! note "Versioning"
    `msspec-next` starts at `v0.0.1` and remains in `0.0.x` until explicitly promoted.
    An automated `E6` gate enforces `version < 0.1.0`.
