# msspec-next (`v0.0.7`)

Modern, **100% pure Fortran 2008+** and Python/ASE engine for multiple-scattering electron
spectroscopy (`PED`/`XPD`/`PhD`, `EIG`, `RFACTOR`, in-memory `phagen`), built around:

- **Zero Fortran 77** — zero `.f`/`.for`/`.f77`/`.inc` files and zero `-std=legacy` flags, enforced automatically by the `E6` engineering gate.
- **Zero global mutable state** and **100% `ALLOCATABLE`** runtime-sized Fortran modules (`8 B` static BSS).
- **Zero Fortran `STOP` calls**; every C ABI call returns an explicit `int32` status code.
- **Deterministic IEEE-754 builds** (`-std=f2008 -fimplicit-none -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`) paired with `cffi` ABI mode.
- **All five MS solvers**: `MI`, `SM`, `SE`, `RE` (renormalization modes `0..5`), and general recursive Möbius `CE`.
- **In-memory pure Fortran 2008+ `phagen` engine** (Desclaux Dirac–Fock atom, Mattheiss muffin-tin superposition, Hedin–Lundqvist/Dirac–Hara/Xα XC, non-relativistic & scalar-relativistic Numerov scattering, dynamic per-type `lmax_mode`, dipole + quadrupole radial integrals) — zero subprocesses and zero temp files.
- **High-level spectroscopy workflows**: `scan_theta`, `scan_phi`, `scan_energy` (PhD), `scan_stereogram`, `run_ped_multi_emitter`, spherical-distance Gaussian analyzer broadening (`angular_acceptance_deg`), and Delaunay empty-sphere packing (`add_empty_spheres`).
- **Typed Python/ASE layer** with zero ASE monkey-patching, frozen configuration dataclasses, HDF5 I/O, and parallel `run_sweep`.
- **Seven-tier evaluation harness (`E0–E6`)** covering schema, math kernels, pure F2008+ `phagen` (NR + SR) + all-20-material end-to-end, physics invariants, 20-material differential parity, performance/memory, and engineering/zero-F77 gates.

## Architecture Overview

| Layer | Location | Role |
|---|---|---|
| Common Fortran | `fortran/common/` | `spec_kinds`, `spec_constants`, `spec_error`, `spec_math` |
| Potential/Scattering | `fortran/phagen/` | `phagen_occ_data`, `phagen_atomic`, `phagen_muffin_tin`, `phagen_xc`, `phagen_scatter_f90`, `phagen_driver` |
| Solver Fortran | `fortran/spec/` | Propagator (OpenMP), `MI`, `SM`, `SE`/`RE`, `CE`, `EIG`, `PED` |
| C ABI | `fortran/c_api/`, `include/msspec_capi.h` | `ISO_C_BINDING` ABI (`v6`) for `cffi` |
| Python API | `src/msspec/` | `cluster`, `config`, `data`, `math`, `phagen`, `ped`, `eig`, `rfactor`, `results`, `sweep` |
| Evaluation Suite | `evals/` | `E0–E6` gates + 20 frozen material oracles + parity audit plot |

!!! note "Versioning"
    `msspec-next` starts at `v0.0.1` and remains in `0.0.x` until explicitly promoted.
    An automated `E6` gate enforces `version < 0.1.0`.
