# msspec-next (`v0.0.46`)

Modern, **100% pure Fortran 2008+** and Python/ASE engine for multiple-scattering electron & X-ray
spectroscopy (`PED`/`XPD`/`SP-PED`/`PhD`, `XAS`/`XMCD`/`XANES`/`EXAFS`, `LEED`, `AED`, `EIG`, `RFACTOR`, in-memory `phagen`), built around:

- **Zero Fortran 77** — zero `.f`/`.for`/`.f77`/`.inc` files and zero `-std=legacy` flags, enforced automatically by the `E6` engineering gate.
- **Zero global mutable state** and **100% `ALLOCATABLE`** runtime-sized Fortran modules (`16 B` static BSS).
- **Zero Fortran `STOP` calls**; every C ABI call returns an explicit `int32` status code.
- **Deterministic IEEE-754 builds** (`-std=f2008 -fimplicit-none -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`) paired with `cffi` ABI mode.
- **Six MS solvers (`MI`, `SM`, `SE`, `RE`, `CE`, `GMRES`) + matrix-free Rehr–Albers**: `MI`, `SM`, `SE`, `RE` (renormalization modes `0..5`), general recursive Möbius `CE`, restarted **Block-`GMRES`** (Dirac propagator, beating `MI` at `N ≥ 34`), and factored Wigner-`d` Rehr–Albers (`ra_cutoff >= 1`) for large clusters (`N = 181, lmax = 11` and `N = 50, lmax = 25` in `RA2/RA3 < 30 s (~27–30 s incl. RA1)`).
- **Full Dirac (spin-orbit & magnetic LSDA `B_xc(r)`) scattering**: continuous `(P, Q)`-matched 1- and 2-channel coupled radial Dirac RK4 solver, radial LSDA `B_xc(r)` (`magnetic_moments_mu_b`), non-collinear Wigner-`d` + `SU(2)` rotations, `MI`/`SE`/`RE`/Block-`GMRES` over 4×-smaller scalar `G_sc`, spin-resolved `PED` / `SP-PED` (`spin_up`, `spin_down`, 3D `P = (Px, Py, Pz)`), and `j_i`-resolved Dirac dipole `XAS`, `XMCD`, & `xmcd_sum_rules`.
- **Five spectroscopies**: `PED`/`XPD`/`SP-PED`/`PhD`, dipole `XAS`/`XANES`/`EXAFS`, `XMCD`, elastic `LEED` & `I(V)`, and Auger electron diffraction `AED`.
- **In-memory pure Fortran 2008+ `phagen` engine** (Desclaux Dirac–Fock atom, Mattheiss muffin-tin superposition, `Z = 1` `hydrogen_radius_ang` + per-atom `mt_radius`/`mt_radius_scale` overrides, Hedin–Lundqvist/Dirac–Hara/Xα XC, NR/SR/Dirac/magnetic-Dirac regular + irregular radial Green's function scattering, dynamic `lmax_mode`, `max_tl`/`tl_threshold` truncation, dipole + quadrupole radial integrals) — zero subprocesses, zero temp files, and strictly positive `HL_COMPLEX` XAS and magnetic `XMCD` across `2..150 eV`.
- **High-level spectroscopy workflows**: `scan_theta`, `scan_phi`, `scan_energy` (PhD), `scan_stereogram`, `run_ped_multi_emitter`, Debye MSD model (`use_debye_model` / `debye_mean_square_displacement`), `vibration_scaling`, `averaged_tl` (`average_tmatrix_debye_waller`), `AEDConfig.vibrations`, per-atom angular cones & `ra_cutoff`/`ra_cutoff_damping`, spherical-distance Gaussian analyzer broadening (`angular_acceptance_deg` + `average_sampling`), and Delaunay empty-sphere packing (`add_empty_spheres`).
- **Ten-tier evaluation harness (`E0–E9`)** including 37-case differential matrix, `mpmath` 128-bit precision checks, exact 2-atom analytic references, `KNOWN_LEGACY_BUGS.json`, full Dirac & spin-orbit verification (`E8`), 5-dataset experimental validation (`E9`), frozen `ABI v17`, default magic-angle `-55°` (`Cu(001) 2p3/2` `r = 1.000000`), `MONO` IMFP, `zgeev` `EIG`, `m_j`-resolved Zeeman MLDAD, Dirac `E2` & `E1–E2` XNCD, `O(1)` adjoint geometry gradients (`msspec.adjoint`), `AAA` rational energy continuation (`msspec.aaa`), `< 650L` split modules, 2-level OpenMP, matrix-free Dirac Rehr–Albers, `PotentialCache`, DFT/KKR importers, `build_slab_emitters`, `fit_structure`, `manylinux_{x86_64,aarch64}` + `macos-15` wheels, `mike` versioned docs, and PyPI OIDC Trusted Publishing.

## Quick Navigation

- [Tutorial](tutorial.md) — end-to-end `PED`, `SP-PED`, `GMRES`, `XMCD`, `PhD`, Rehr–Albers, `XAS`, `LEED`, `AED`, `EIG`, and `RFACTOR` walkthroughs.
- [API Reference](api.md) — full module documentation generated via `mkdocstrings`.
- [examples/quickstart.ipynb](https://github.com/medmo13/msspec-next/blob/main/examples/quickstart.ipynb) — runnable Jupyter walkthrough (verified in CI for `v0.0.32`).

## Architecture Overview

| Layer | Location | Role |
|---|---|---|
| Layer 0: Core | `fortran/core/` | `spec_kinds`, `spec_constants`, `spec_error`, `spec_math`, `spec_spin_angular` |
| Layer 1: Basis | `fortran/basis/` | `spec_types`, `spec_basis` |
| Layer 2a: Potential | `fortran/potential/` | `phagen_occ_data`, `phagen_atomic`, `phagen_muffin_tin`, `phagen_xc` |
| Layer 2b: Single-site | `fortran/single_site/` | `phagen_scatter_scalar`, `phagen_scatter_dirac`, `phagen_driver` |
| Layer 3: Propagator | `fortran/propagator/` | `spec_propagator` (OpenMP), `spec_propagator_dirac`, `spec_rehr_albers` |
| Layer 4: Solvers | `fortran/solvers/` | `spec_tau_mi`, `spec_tau_sm`, `spec_tau_se_re`, `spec_tau_ce`, `spec_eig` |
| Layer 5: Coupling | `fortran/coupling/` | `spec_dipole_scalar`, `spec_quadrupole_scalar`, `spec_dipole_dirac`, `spec_quadrupole_dirac` |
| Layer 6: Spectroscopies | `fortran/spectroscopies/` | `spec_ped`, `spec_ped_dirac`, `spec_xas`, `spec_xas_dirac`, `spec_leed`, `spec_aed` |
| Layer 7: C ABI | `fortran/c_api/`, `include/msspec_capi.h` | Frozen struct-based `ISO_C_BINDING` ABI (`v17`) with `struct_size` + TLS `msspec_last_error` |
| Python API | `src/msspec/` | `cluster`, `config`, `data`, `math`, `phagen`, `phagen_bridge`, `potential`, `importers`, `adjoint`, `aaa`, `fit`, `ped`, `xas`, `leed`, `aed`, `eig`, `rfactor`, `results`, `sweep` |
| Evaluation Suite | `evals/` | `E0–E9` gates + 20 frozen material oracles + scaling & parity audit figures |

!!! note "Versioning"
    `msspec-next` starts at `v0.0.1` and remains in `0.0.x` until explicitly promoted.
    An automated `E6` gate enforces `version < 0.1.0`.
