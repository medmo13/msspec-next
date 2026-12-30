# msspec-next (`v0.0.12`)

Modern, **100% pure Fortran 2008+** and Python/ASE engine for multiple-scattering electron & X-ray
spectroscopy (`PED`/`XPD`/`PhD`, `XAS`/`XANES`/`EXAFS`, `LEED`, `AED`, `EIG`, `RFACTOR`, in-memory `phagen`), built around:

- **Zero Fortran 77** — zero `.f`/`.for`/`.f77`/`.inc` files and zero `-std=legacy` flags, enforced automatically by the `E6` engineering gate.
- **Zero global mutable state** and **100% `ALLOCATABLE`** runtime-sized Fortran modules (`8 B` static BSS).
- **Zero Fortran `STOP` calls**; every C ABI call returns an explicit `int32` status code.
- **Deterministic IEEE-754 builds** (`-std=f2008 -fimplicit-none -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`) paired with `cffi` ABI mode.
- **All five MS solvers + matrix-free Rehr–Albers**: `MI`, `SM`, `SE`, `RE` (renormalization modes `0..5`), general recursive Möbius `CE`, and factored Wigner-`d` Rehr–Albers (`ra_cutoff >= 1`) for large clusters (`N = 181, lmax = 11` and `N = 50, lmax = 25` in `< 30 s`).
- **Four spectroscopies**: `PED`/`XPD`/`PhD`, dipole `XAS`/`XANES`/`EXAFS`, elastic `LEED` & `I(V)`, and Auger electron diffraction `AED`.
- **In-memory pure Fortran 2008+ `phagen` engine** (Desclaux Dirac–Fock atom, Mattheiss muffin-tin superposition, Hedin–Lundqvist/Dirac–Hara/Xα XC, non-relativistic & scalar-relativistic Numerov scattering, dynamic per-type `lmax_mode`, dipole + quadrupole radial integrals) — zero subprocesses and zero temp files.
- **High-level spectroscopy workflows**: `scan_theta`, `scan_phi`, `scan_energy` (PhD), `scan_stereogram`, `run_ped_multi_emitter`, spherical-distance Gaussian analyzer broadening (`angular_acceptance_deg`), and Delaunay empty-sphere packing (`add_empty_spheres`).
- **Eight-tier evaluation harness (`E0–E7`)** including 37-case differential matrix, `mpmath` 128-bit precision checks, exact 2-atom analytic references, `KNOWN_LEGACY_BUGS.json`, metamorphic/Hypothesis fuzzing, GitHub Actions CI (`.github/workflows/ci.yml`), and executable `examples/quickstart.ipynb`.

## Architecture Overview

| Layer | Location | Role |
|---|---|---|
| Common Fortran | `fortran/common/` | `spec_kinds`, `spec_constants`, `spec_error`, `spec_math` |
| Potential/Scattering | `fortran/phagen/` | `phagen_occ_data`, `phagen_atomic`, `phagen_muffin_tin`, `phagen_xc`, `phagen_scatter_f90`, `phagen_driver` |
| Solver Fortran | `fortran/spec/` | Propagator (OpenMP), `rehr_albers`, `MI`, `SM`, `SE`/`RE`, `CE`, `EIG`, `PED`, `XAS`, `LEED`, `AED` |
| C ABI | `fortran/c_api/`, `include/msspec_capi.h` | `ISO_C_BINDING` ABI (`v8`) for `cffi` |
| Python API | `src/msspec/` | `cluster`, `config`, `data`, `math`, `phagen`, `ped`, `xas`, `leed`, `aed`, `eig`, `rfactor`, `results`, `sweep` |
| Evaluation Suite | `evals/` | `E0–E6` gates + 20 frozen material oracles + scaling & parity audit figures |

!!! note "Versioning"
    `msspec-next` starts at `v0.0.1` and remains in `0.0.x` until explicitly promoted.
    An automated `E6` gate enforces `version < 0.1.0`.
