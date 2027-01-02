# msspec-next

Modern, **100% pure Fortran 2008+** and Python/ASE multiple-scattering electron & X-ray spectroscopy engine (`v0.0.46`, frozen **C ABI `v17`**).

## Key Capabilities

- **Zero Fortran 77 (`E6`-enforced):** Every Fortran module compiles under `-std=f2008 -fimplicit-none -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`, organized into 8 layers (0–7, 9 directories: `core/`, `basis/`, `potential/`, `single_site/`, `propagator/`, `solvers/`, `coupling/`, `spectroscopies/`, `c_api/`), with zero `.f`/`.for`/`.f77`/`.inc` files, zero `COMMON`, zero `EQUIVALENCE`, zero `STOP`, zero static BSS bloat (`16 B`), and zero `-std=legacy` flags.
- **Full Dirac (spin-orbit & magnetic LSDA) scattering:** Exact `(κ, μ)` Clebsch–Gordan spin-angular algebra (`spec_spin_angular.f90`), `basis_t` descriptor (`spec_basis.f90`), continuous `(P, Q)`-matched radial Dirac RK4 solver with uniform `B_xc` or radial LSDA `B_xc(r)` (`compute_lsda_bxc_radial`, Gunnarsson–Lundqvist 1976) and non-collinear `(theta_m, phi_m)` rotations (`phagen_scatter_dirac.f90`), sparse CG-transformed propagator with dense `MI`, `SE`, `RE` (modes `0..5`), and restarted **Block-`GMRES`** via 4×-smaller scalar `G_sc` (`spec_propagator_dirac.f90`, beating `MI` at `N ≥ 34`), relativistic E1 coupling (`spec_dipole_dirac.f90`), spin-resolved `PED` / `SP-PED` (`spin_up`, `spin_down`, 3D `P = (Px, Py, Pz)`), and `j_i`-resolved Dirac dipole `XAS`, `XMCD`, & Thole–Carra–Chen sum rules (`xmcd_sum_rules`).
- **In-memory pure Fortran 2008+ `phagen` engine:** Desclaux single-configuration Dirac–Fock atomic solver (`phagen_atomic.f90`), Mattheiss superposition + Norman muffin-tin radii + `Z = 1` `hydrogen_radius_ang` + per-atom `mt_radius` / `mt_radius_scale` overrides + linear-log mesh (`phagen_muffin_tin.f90`), Hedin–Lundqvist / Dirac–Hara / Xα exchange-correlation + scalar-relativistic correction (`phagen_xc.f90`), NR, SR, Dirac, and **spin-polarized magnetic Dirac** regular + irregular radial Green's function solvers (`phagen_scatter_scalar.f90`, `phagen_scatter_dirac.f90`, `phagen_driver.f90`) with dynamic `lmax_mode`, `max_tl`, and `tl_threshold` truncation — zero subprocesses, zero temp files, and strictly positive `HL_COMPLEX` XAS and magnetic `XMCD` across `2..150 eV`.
- **Multiple spectroscopies:** `PED` / `XPD` / `SP-PED` / `PhD`, dipole `XAS` / `XMCD` / `XANES` / `EXAFS` (`msspec.xas`), elastic `LEED` & `I(V)` (`msspec.leed`), and Auger electron diffraction `AED` (`msspec.aed`).
- **Six multiple-scattering solvers (`MI`, `SM`, `SE`, `RE`, `CE`, `GMRES`) + matrix-free Rehr–Albers:** matrix inversion (`MI`), Sherman–Morrison (`SM`), unified series/renormalized expansion (`SE`/`RE` with modes `0..5`), general recursive Möbius cluster expansion (`CE`), restarted `GMRES(m)` (Dirac propagator), and **matrix-free Rehr–Albers (`ra_cutoff >= 1`)** enabling `N = 181, lmax = 11` (`10.4 GB` dense `TG`) and `N = 50, lmax = 25` (`17.4 GB` dense `TG`) in `RA2/RA3 < 30 s (~27–30 s incl. RA1)` with flat memory.
- **High-level spectroscopy workflows:** `scan_theta`, `scan_phi`, `scan_energy` (PhD `EnergyScanResult`), `scan_stereogram`, `run_ped_multi_emitter`, Debye MSD model (`use_debye_model` / `debye_mean_square_displacement`), `vibration_scaling`, `averaged_tl` (`average_tmatrix_debye_waller` / `DWSPH`), `AEDConfig.vibrations`, per-atom angular cones (`forward_angle`, `backward_angle`) and `ra_cutoff` / `ra_cutoff_damping`, spherical-distance Gaussian analyzer broadening (`angular_acceptance_deg` + `average_sampling` concentric-ring quadrature), and Delaunay empty-sphere packing (`add_empty_spheres`).
- **Spectral radius (`EIG`), vectorized reliability factors (`RFACTOR`), and parallel sweeps (`msspec.sweep`)** with automatic single-thread BLAS/OpenMP worker guards.
- **Six MS solvers (`MI`, `SM`, `SE`, `RE`, `CE`, `GMRES`) + matrix-free hybrid Dirac Rehr–Albers + 2-level OpenMP:** Includes shell-block Jacobi right-preconditioned `Block-GMRES`, scalar `GMRES` via `spec_basis.f90`, matrix-free hybrid Dirac Rehr–Albers (`spec_rehr_albers_dirac.f90`, `Au(001) 4f` `N = 200, lmax = 8` in `13.05 s` at `406.9 MB` peak RSS), and runtime OpenMP thread control (`set_num_threads` / `SolverConfig.num_threads`, `2.77×` on 4 threads at `N = 125`).
- **Two-stage `PotentialCache`, DFT/KKR importers, `E2` quadrupole, slab/fit & `E9` workflows:** `PotentialCache` (`mt_context_t`, `2.7–3.0×` faster energy scans), SPR-KKR `.pot` / QE `pp.x` / VASP `LOCPOT+CHGCAR` importers (`msspec.importers`), full `(P_c, Q_c)` relativistic dipole integrals, scalar `E2` quadrupole & `E1–E2` XNCD interference (`spec_quadrupole_scalar.f90`), versioned JSON/HDF5 serialization (`schema_version = 1`), `build_slab_emitters`, frozen-potential R-factor fitting (`msspec.fit`), and exchange-split Fe `3p` MLDAD (`run_ped_dirac_exchange_split`).
- **CI, Packaging & Docs:** Frozen struct-based C ABI `v17` (field-0 `struct_size` + TLS `msspec_last_error`), modular `< 650L` split Fortran/Python modules, hard-gated `manylinux_{x86_64,aarch64}` + `macos-15` binary wheels (best-effort `win_amd64`), versioned `mike` docs (`docs.yml`), PyPI/TestPyPI OIDC Trusted Publishing (`publish.yml`), automated GitHub Releases, nightly evals, and `E0–E9` evaluation harness.
- **Horizon 2 Breakthroughs (`v0.0.46`, `ABI v17` frozen):**
  - **`O(1)` adjoint geometry gradients (`msspec.adjoint`, `fit_structure(..., use_adjoint=True)`):** Pole-free homogeneous solid-harmonic derivative + single LU factorization of `(I - TG)` delivers all `3N` coordinate gradients simultaneously (`max rel err = 1.55e-8` vs central FD incl. exact `z`-axis pairs); `L-BFGS-B` reaches `R_2 = 8.02e-18` in `15` evals vs `159` for Nelder–Mead (`10.6×` fewer solves).
  - **Adaptive Antoulas–Anderson (`AAA`) rational energy continuation (`msspec.aaa`):** Overdetermined NST-AAA with automatic Froissart-doublet and real-axis spurious-pole cleanup backed by `PotentialCache` (`scan_energy_aaa`, `run_xas_aaa`, `run_xmcd_aaa`), achieving `rel L_2 = 2.31e-4` and **`7.39×` speedup** on a `200`-pt `Cu` K-edge XAS/EXAFS scan (`24` solves, `10` support nodes).

## Verified Evaluation Summary (`v0.0.46`)

| Tier | Scope | Key Result |
|---|---|---|
| `E0` | Input equivalence schema | 0 round-trip diffs; `VINT` mismatch caught |
| `E1` | Math kernels (`L ≤ 60`) | `Y_lm` rel `3.7e-14`; `h_l^(1)` `5.0e-14`; Wigner-d `2.4e-15`; Gaunt `2.8e-15` |
| `E2` | Pure F2008+ `phagen` (NR + SR) + 20-mat e2e | Numerov optical thm `4.4e-16`; `MgO` SR `tl = 7.4e-7`; all 20 e2e PASS |
| `E3` | Physics invariants & 5 solvers | `0-ULP` determinism; `MI↔SM`/`SE`/`CE` `≤ 2.4e-15`; `RE↔MI` `≤ 8.8e-14`; `C4` `2.8e-16` |
| `E4` | 20-material differential parity (`lmax=11`) | All 20 PASS: max dir `4.0e-6`, max cross `6.8e-6`, min `r = 0.9999999997`; `lmax=25` dynamic OK |
| `E5` | Performance & memory | Static BSS `16 B`; 100× RSS growth `< 0.1 MB` |
| `E6` | Engineering & zero-F77 gates | `version = 0.0.32 < 0.1.0`; `f77_files = []`; `legacy_compiler_flags = []`; zero `STOP` symbols |
| `E7` | 37-case differential matrix, `mpmath` 128-bit & 2-atom analytic | 30 PASS, 7 confirmed legacy bugs (`KNOWN_LEGACY_BUGS.json`), 0 DIFF; `ylm_all(60)` `3.5e-14`; `AED` `3.7e-16`, `LEED` `2.9e-13` |
| `E8` | Full Dirac (spin-orbit, Block-`GMRES` & radial LSDA `XMCD`) | CG `2.2e-16`; `c→∞` PED/XAS `≤ 3.6e-16`; `Block-GMRES↔MI` `< 1e-10` (beats `MI` at `N ≥ 34`); `LSDA XMCD` flip `4.3e-16`; sum rules verified |
| `Exp` | Real experimental validation | `Ag(001)` 2D XPD `R_a = 0.570, r = 0.466`; `Sb/Ag(111)` `90 eV` `R_a = 0.0048, r = 0.991` |
| `Val` | Relativistic benchmarks | Subsurface `Au(001)` `4f` (`46°` vs `[101] 45.0°`) & `Pt(111)` `4f` (`35°` vs `[110] 35.3°`); bcc `Fe(001)` SCF `3d` white-line `L2,3` `XMCD` (`N = 9..51`, `m_L/m_S = +0.028..+0.031` vs Chen 1995 `+0.043`, `0` warnings, `v0.0.32`) |
| `E9` | 5-dataset experimental & canonical validation | `Ag(001) 3d` PED `r = 0.9745, R_P = 0.0203`; Fe `L2,3` XMCD flip; Cu `E2` `C4v` (`0.0`); `Cu(001)` LEED `I(V)`; `Au(001) 4f` SP-PED (`|P| = 0.469`, RA vs MI `1.16e-15`) |
| `San` | Runtime sanitizers | `ASan + UBSan` and `-finit-real=snan -fcheck=all -ffpe-trap` clean (incl. `OMP_NUM_THREADS=4`) |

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

See [docs/tutorial.md](docs/tutorial.md) and [examples/quickstart.ipynb](examples/quickstart.ipynb) for complete worked examples covering `PED`, `SP-PED`, `GMRES`, `PhD`, Rehr–Albers, `XAS`, `XMCD`, `LEED`, `AED`, `EIG`, `RFACTOR`, and `add_empty_spheres`.

## Versioning

Starts at `v0.0.1` and stays in `0.0.x` until explicitly approved for `0.1.0`.
