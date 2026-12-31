# msspec-next

Modern, **100% pure Fortran 2008+** and Python/ASE multiple-scattering electron & X-ray spectroscopy engine (`v0.0.15`).

## Key Capabilities

- **Zero Fortran 77 (`E6`-enforced):** Every Fortran module compiles under `-std=f2008 -fimplicit-none -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`, organized into 7 orthogonal layers (`core/`, `basis/`, `potential/`, `single_site/`, `propagator/`, `solvers/`, `coupling/`, `spectroscopies/`, `c_api/`), with zero `.f`/`.for`/`.f77`/`.inc` files, zero `COMMON`, zero `EQUIVALENCE`, zero `STOP`, zero static BSS bloat (`8 B`), and zero `-std=legacy` flags.
- **Non-magnetic full Dirac (spin-orbit) scattering:** Exact `(κ, μ)` Clebsch–Gordan spin-angular algebra (`spec_spin_angular.f90`), `basis_t` descriptor (`spec_basis.f90`), coupled 2×2 radial Dirac RK4 solver (`phagen_scatter_dirac.f90`), sparse CG-transformed Dirac propagator and matrix-inversion operator (`spec_propagator_dirac.f90`), relativistic E1 coupling (`spec_dipole_dirac.f90`), spin-resolved `PED` / `SP-PED` returning `spin_up`, `spin_down`, and 3D spin polarization `P = (Px, Py, Pz)` (`spec_ped_dirac.f90`), and `j_i`-resolved Dirac dipole `XAS` (`spec_xas_dirac.f90`), selected automatically via `MuffinTinConfig(relativistic_mode="dirac")`.
- **In-memory pure Fortran 2008+ `phagen` engine:** Desclaux single-configuration Dirac–Fock atomic solver (`phagen_atomic.f90`), Mattheiss superposition + Norman muffin-tin radii + linear-log mesh (`phagen_muffin_tin.f90`), Hedin–Lundqvist / Dirac–Hara / Xα exchange-correlation + scalar-relativistic correction (`phagen_xc.f90`), NR and SR linear-log Numerov scattering with dynamic per-type `lmax_mode` and dipole/quadrupole radial integrals (`phagen_scatter_f90.f90`, `phagen_driver.f90`) — zero subprocesses, zero temp files.
- **Multiple spectroscopies:** `PED` / `XPD` / `PhD`, dipole `XAS` / `XANES` / `EXAFS` (`msspec.xas`), elastic `LEED` & `I(V)` (`msspec.leed`), and Auger electron diffraction `AED` (`msspec.aed`).
- **All five PED multiple-scattering solvers + matrix-free Rehr–Albers:** matrix inversion (`MI`), Sherman–Morrison (`SM`), unified series/renormalized expansion (`SE`/`RE` with modes `0..5`), general recursive Möbius cluster expansion (`CE`), and **matrix-free Rehr–Albers (`ra_cutoff >= 1`)** enabling `N = 181, lmax = 11` (`10.4 GB` dense `TG`) and `N = 50, lmax = 25` (`17.4 GB` dense `TG`) in `< 30 s` with flat memory.
- **High-level spectroscopy workflows:** `scan_theta`, `scan_phi`, `scan_energy` (PhD `EnergyScanResult`), `scan_stereogram`, `run_ped_multi_emitter`, spherical-distance Gaussian analyzer broadening (`PEDResult.broaden` / `DetectorConfig.angular_acceptance_deg`), and Delaunay empty-sphere packing (`add_empty_spheres`).
- **Spectral radius (`EIG`), vectorized reliability factors (`RFACTOR`), and parallel sweeps (`msspec.sweep`)** with automatic single-thread BLAS/OpenMP worker guards.
- **CI & Docs:** GitHub Actions workflow (`.github/workflows/ci.yml`), `.pre-commit-config.yaml`, `examples/quickstart.ipynb`, and strict `MkDocs Material` documentation.

## Verified Evaluation Summary (`v0.0.15`)

| Tier | Scope | Key Result |
|---|---|---|
| `E0` | Input equivalence schema | 0 round-trip diffs; `VINT` mismatch caught |
| `E1` | Math kernels (`L ≤ 60`) | `Y_lm` rel `3.7e-14`; `h_l^(1)` `5.0e-14`; Wigner-d `2.4e-15`; Gaunt `2.8e-15` |
| `E2` | Pure F2008+ `phagen` (NR + SR) + 20-mat e2e | Numerov optical thm `4.4e-16`; `MgO` SR `tl = 7.4e-7`; all 20 e2e PASS |
| `E3` | Physics invariants & 5 solvers | `0-ULP` determinism; `MI↔SM`/`SE`/`CE` `≤ 2.4e-15`; `RE↔MI` `≤ 8.8e-14`; `C4` `2.8e-16` |
| `E4` | 20-material differential parity (`lmax=11`) | All 20 PASS: max dir `4.0e-6`, max cross `6.8e-6`, min `r = 0.9999999997`; `lmax=25` dynamic OK |
| `E5` | Performance & memory | Static BSS `8 B`; 100× RSS growth `0.0 MB` |
| `E6` | Engineering & zero-F77 gates | `version = 0.0.15 < 0.1.0`; `f77_files = []`; `legacy_compiler_flags = []`; zero `STOP` symbols |
| `E7` | 37-case differential matrix, `mpmath` 128-bit & 2-atom analytic | 30 PASS, 7 confirmed legacy bugs (`KNOWN_LEGACY_BUGS.json`), 0 DIFF; `ylm_all(60)` `3.5e-14`; `AED` `3.7e-16`, `LEED` `2.9e-13` |
| `E8` | Non-magnetic full Dirac & spin-orbit | CG unitarity `< 1e-14`; optical thm `< 1e-11`; `c→∞` PED/XAS & subshell additivity `< 1e-12`; `Au 2p3/2` Fano helicity reversal `< 1e-12`; `C4` `< 1e-11` |
| `Exp` | Real experimental validation (`evals/validate_experimental.py`) | `Ag(001)` 2D XPD `R_a = 0.570, r = 0.466` (`φ₀ = 38.0°`); `Sb/Ag(111)` `90 eV` `R_a = 0.0048, r = 0.991` |
| `San` | Runtime sanitizers | `ASan + UBSan` and `-finit-real=snan -fcheck=all -ffpe-trap` clean |

## Quickstart

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev,plot,docs]"
.venv/bin/ruff check src tests evals
.venv/bin/pyright
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/pytest -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m evals.runner
.venv/bin/mkdocs build --strict
```

See [docs/tutorial.md](docs/tutorial.md) and [examples/quickstart.ipynb](examples/quickstart.ipynb) for complete worked examples covering `PED`, `PhD`, Rehr–Albers, `XAS`, `LEED`, `AED`, `EIG`, `RFACTOR`, and `add_empty_spheres`.

## Versioning

Starts at `v0.0.1` and stays in `0.0.x` until explicitly approved for `0.1.0`.
