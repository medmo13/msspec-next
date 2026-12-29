# msspec-next (`v0.0.1`)

Modern Fortran 2008+ and Python/ASE engine for multiple-scattering electron spectroscopy
(`PED`/`XPD`/`PhD`, `EIG`, `RFACTOR`), built around:

- **Zero global mutable state** and **100% `ALLOCATABLE`** runtime-sized Fortran modules.
- **Zero Fortran `STOP` calls**; every C ABI call returns an explicit `int32` status code.
- **Deterministic IEEE-754 builds** (`-ffp-contract=off -fno-fast-math`) paired with `cffi` ABI mode.
- **Typed Python/ASE layer** with zero ASE monkey-patching and frozen configuration dataclasses.
- **Three-level parity & eval harness** (`E0` input schema, `E1` math kernels, `E6` engineering gates).

!!! note "Versioning"
    `msspec-next` starts at `v0.0.1` and remains in `0.0.x` until explicitly promoted.
    An automated `E6` gate enforces `version < 0.1.0`.
