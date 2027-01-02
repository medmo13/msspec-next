# Changelog

All versions remain in `0.0.x` until explicitly approved for `0.1.0`.

## v0.0.46
- **`O(1)` adjoint geometry gradients (`src/msspec/adjoint.py`, `src/msspec/fit.py`):**
  - Implemented exact vectorized scalar multiple-scattering forward model and pole-free homogeneous solid-harmonic derivative (`arctan2(hypot(x, y), z)` + Condon–Shortley spherical-tensor recursion) solving `(I - TG) tau = T_abs` and `(I - TG)^H lam = dL/dtau*` in a single LU factorization for all `3N` coordinate gradients simultaneously.
  - Verified `< 1e-11` forward parity vs Fortran `run_ped(MI)` and **`max rel err = 1.55e-8`** vs central finite differences across all 12 coordinates (including exact `θ = π` z-axis pairs and nonzero Debye–Waller `uj2`).
  - Wired `use_adjoint=True` (`L-BFGS-B` with `jac=True`, `ftol=1e-15`, `gtol=1e-10`) into `fit_structure(...)`: converges to `R_2 = 8.02e-18` in **`15` evaluations** vs `159` evaluations for Nelder–Mead (**`10.6×` fewer solves**).
- **Adaptive Antoulas–Anderson (`AAA`) rational energy continuation (`src/msspec/aaa.py`):**
  - Implemented overdetermined Nakatsukasa–Sète–Trefethen `AAA` barycentric rational continuation with automatic Froissart-doublet and real-axis spurious-pole cleanup (`|Im(p)| < 0.008 * z_span`), wrapped around `PotentialCache` (`aaa_approximate`, `scan_energy_aaa`, `run_xas_aaa`, `run_xmcd_aaa`).
  - Verified on a `200`-pt `Cu` K-edge XAS/EXAFS scan: **`24` solves (`10` support nodes, `1` spurious pole cleaned), `rel L_2 = 2.31e-4`, `7.39×` speedup (`3.75 s → 0.51 s`)**.
- **Docs CI fix (`.github/workflows/docs.yml`):** Prepended `$PWD/.venv/bin` to `PATH` so `mike` finds `mkdocs` in CI, and removed duplicate `tags:` push trigger that caused `concurrency` cancellation.
- **Validation figure & gates (`evals/reports/v0.0.46_horizon2_breakthroughs.png`, `evals/reports/v0.0.46.json`, `ABI v17` frozen):** `ruff`/`pyright` 0 errors, full pytest + `E0–E9` + `20/20` legacy oracles PASS, `mkdocs build --strict` green.

## v0.0.45
- **Versioned `mike` docs deployment (`.github/workflows/docs.yml`, `pyproject.toml`):** Added `"mike>=2.1"` to the `docs` extra and upgraded `docs.yml` (AST-only, zero Fortran build, Node-24 actions) to push versioned docs + `latest` alias via `mike deploy --push --update-aliases` / `mike set-default --push latest` and publish via `actions/upload-pages-artifact@v5` + `actions/deploy-pages@v5`.
- **PyPI / TestPyPI OIDC Trusted Publishing (`.github/workflows/publish.yml`):** Added manual `workflow_dispatch` release workflow using `pypa/gh-action-pypi-publish@release/v1` with `id-token: write` and `testpypi`/`pypi` target selector (zero stored API tokens).
- **Workflow verification (`tests/test_v0045_workflows.py`):** Validates `mike` AST-only docs workflow, OIDC Trusted Publishing workflow, and approved wheel platform matrix (`manylinux_{x86_64,aarch64}`, `macos-15`, best-effort `win_amd64`).
- **Verified gates (`evals/reports/v0.0.45.json`, `ABI v17` frozen):** `ruff`/`pyright` 0 errors (`87` files), full pytest + `E0–E9` + `20/20` legacy oracles PASS, `mkdocs build --strict` in `1.11 s`.

## v0.0.44
- **True `m_j`-resolved core-level Zeeman shifts (`ABI v17` frozen, zero struct changes):**
  - Added reserved `flags` bit 3 (`btest(req%flags, 3)`) per-`(kap_i, mu_i)` core-sublevel spectral weights `w_sub = real(req%rad_rel(ch_i), wp)` inside `fortran/spectroscopies/spec_ped_dirac.f90`.
  - Updated `run_ped_dirac_exchange_split` in `src/msspec/ped.py` with `mj_resolved=True` / Landé-`g_j` Lorentzian Zeeman sublevel shifts (`_mj_zeeman_sublevel_weights`) producing bipolar MLDAD contrast reversing identically under `M -> -M` (`< 1e-12`).
- **Relativistic Dirac `E2` quadrupole & `E1–E2` XNCD (`ABI v17` frozen, zero struct changes):**
  - Added `fortran/coupling/spec_quadrupole_dirac.f90` (spin-diagonal Clebsch–Gordan transformation of `spec_quadrupole_scalar::build_e2_matrix` into the `(kappa, mu)` basis) and wired it into `fortran/spectroscopies/spec_xas_dirac.f90` and `src/msspec/xas.py::run_xas_dirac_point` via reserved `flags` bits `0–2` (supporting both `size == 2` and `size >= 6` `rad_rel` buffers).
  - Verified `1s → 3d` `C4v` angular invariance (`rtol=1e-12`), `e_g` (`x^2`) vs `t_{2g}` (`xy`) quadrupole contrast, non-relativistic scalar parity (`< 1e-11`), and odd chiral `E1–E2` XNCD reversal under `k_ph → −k_ph` (`< 1e-12`).
- **Modular `< 650L` splits across all 5 remaining `> 900L` files (zero numerical drift):**
  - `spec_block_gmres.f90` (`1348L`) → `spec_block_gmres_precond.f90` (`516L`) + `spec_block_gmres_ortho.f90` (`196L`) + `spec_block_gmres_scalar.f90` (`328L`) + facade `spec_block_gmres.f90` (`445L`).
  - `phagen_driver.f90` (`1048L`) → `phagen_driver_scalar.f90` (`379L`) + `phagen_driver_dirac.f90` (`488L`) + `phagen_driver_ext.f90` (`215L`) + facade `phagen_driver.f90` (`21L`).
  - `phagen_muffin_tin.f90` (`904L`) → `phagen_muffin_tin_helpers.f90` (`290L`) + `phagen_muffin_tin.f90` (`639L`).
  - `src/msspec/phagen.py` (`1427L`) → `_phagen_common.py` (`525L`) + `_phagen_dirac.py` (`517L`) + facade `phagen.py` (`481L`).
  - `src/msspec/data.py` (`1284L`) → `_data_tables.py` (`1204L`, static table) + `data.py` (`85L`).
- **CI & Wheels fixes from `v0.0.43`:**
  - Guarded local `../rebuild_MI/old_lmax11/Cu` parity test in `tests/test_v0043_features.py` with `@pytest.mark.skipif` plus standalone `test_source_config_default_magic_angle`.
  - Switched `manylinux` wheel images to `manylinux_2_28` (with `powertools`/`crb` enabled for `openblas-devel`/`lapack-devel`), set `MACOSX_DEPLOYMENT_TARGET = "15.0"` for `delocate-wheel` on `macos-15`, and scoped `-Wno-maybe-uninitialized` strictly to GNU `< 15.0` in `CMakeLists.txt`.
- **Verified gates (`tests/test_v0044_features.py`, `evals/reports/v0.0.44.json`):** `ZERO_MISSING_INTERNAL_SYMBOLS`, `10/10` strict-debug (`-DMSSPEC_DEBUG_CHECKS=ON`) in `1.94 s`, `132/132` release pytest, `ruff`/`pyright` 0 errors (`86` files), `E0–E9` + `20/20` legacy oracles PASS, `mkdocs build --strict` in `0.63 s`.

## v0.0.43
- **Default magic-angle photon incidence (`src/msspec/config.py`):** Changed `SourceConfig.theta_deg` default from `0.0°` → **`-55.0°`** (matching Legacy MsSpec and Fortran `spec_capi_types.f90:78`), lifting default `Cu(001) 2p3/2` vs Legacy `results.dat` (`lmax = 11`, `HEDIN_LUNDQVIST_COMPLEX`) to **`pearson_r = 1.000000`**. Added explicit `theta_deg=0.0` to the normal-incidence `C4` test in `tests/test_dirac_spectro.py`.
- **Zero remaining `NotImplementedError` stubs (`ABI v17` frozen):**
  - Implemented `MeanFreePathModel.MONO` (`imfp == 1`, Seah & Dench 1979 monolayer formula) in `fortran/basis/spec_types.f90` and `src/msspec/_common.py`.
  - Implemented `EIGConfig(method="inversion")` (`spectral_radius_dense` via LAPACK `zgeev`, code `2`) in `fortran/solvers/spec_eig.f90`, `fortran/c_api/spec_spectro_capi.f90`, and `src/msspec/eig.py` (agrees with `Block-Arnoldi` to `7e-15` on degenerate `Cu4` where naive power iteration stalls at 500 iterations).
- **Zero-allocation paired Dirac Rehr–Albers & GCC 14 OpenMP fix:**
  - Replaced per-call heap allocations and duplicate `+r`/`-r` calls in `fortran/propagator/spec_rehr_albers_dirac.f90` with zero-allocation `build_ra_factors_pair` using exact inversion symmetry `d^l_{m,μ}(π−θ) e^{±im(φ+π)} = (−1)^l d^l_{m,−μ}(θ) e^{±imφ}` inside an OpenMP `block` workspace (exact `θ = π` z-axis `ra_cutoff = 2` matches dense Dirac `MI` to `2.657e-16`; near-field guard `kw = 0.35 + 0.1j` matches `MI` to `2.655e-16`; `Au200 lmax = 8 ra = 3` peak RSS `503.8 MB < 512 MB`).
  - Moved OpenMP thread-local allocatables in `fortran/propagator/spec_rehr_albers.f90` into an inner `block` to eliminate GCC 14 `-Werror=maybe-uninitialized` on `manylinux_x86_64`.
- **Wheel CI hardening (`.github/workflows/wheels.yml`, `pyproject.toml`):** Hard-gated `manylinux_x86_64` + `manylinux_aarch64` + `macos-15` (`arm64`) with `win_amd64` kept `experimental: true` (dropped retired `macos-14` and `macos-15-intel`), upgraded to `actions/checkout@v5` and `pypa/cibuildwheel@v2.23.3`, and added `dnf install` fallback before `yum install` for `manylinux`.
- **Verified gates (`tests/test_v0043_features.py`, `evals/reports/v0.0.43.json`):** `79/79` + `18/18` edited tests pass (split wall-clock OpenMP assertion in `tests/test_v0038_features.py` into `@pytest.mark.benchmark`), `4/4` strict-debug (`-DMSSPEC_DEBUG_CHECKS=ON`) pass on `test_v0043_features.py`, `ruff`/`pyright` 0 errors (`82` files), `mkdocs build --strict` in `3.82 s`, `E0–E9` + `20/20` legacy oracles PASS.

## v0.0.42
- **Final ABI `v17` & schema `v1` freeze audit (`tests/test_v0042_freeze_audit.py`):** Locks `EXPECTED_ABI_VERSION == 17`, exact 7 C/Fortran descriptor byte sizes (`[72, 56, 96, 192, 168, 120, 32]`), `SCHEMA_VERSION == 1`, zero Fortran 77 (`E6`), `E0–E9` tier coverage, and strict `0.0.x` versioning (`0.0.42 < 0.1.0`).
- **Release workflow fix (`.github/workflows/release.yml`):** Fixed `--generate-release-notes` → `--generate-notes` caught by `v0.0.41` CI.
- **Live 3-code benchmark (`evals/benchmark_three_codes.py`, `evals/reports/v0.0.42_three_codes_benchmark.{json,png}`):** Legacy MsSpec (F77) vs Fresh Local EDAC (C++) vs `msspec-next v0.0.42` (`lmax = 11`):
  - `Ag(001) 3d (N=14)`: `r(next,Old) = 0.9852 (R_P = 0.0229)`, `r(next,EDAC) = 0.9483`; `t = 0.50 s` vs `1.13 s` Old (`2.26×` faster), `GMRES` RSS `184.7 MB` vs `212.1 MB` Old (`EDAC 0.22 s, 5.1 MB`).
  - `Cu(001) 2p3/2 (N=14)`: `r(next,Old) = 0.8312`, `r(next,EDAC) = 0.8354`; `t = 0.49 s` vs `1.05 s` Old (`2.14×` faster), `GMRES` RSS `180.1 MB` vs `210.9 MB` Old (`EDAC 0.17 s, 5.5 MB`).
  - `MgO(001) Mg 2p (N=23)`: `r(next,Old) = 0.9847 (R_P = 0.1341)`, `r(next,EDAC) = 0.9724`; `t = 1.63 s` vs `3.07 s` Old (`1.88×` faster), `GMRES` RSS `295.4 MB` vs `325.3 MB` Old (`EDAC 0.30 s, 5.3 MB`).
  - `Au(001) 4f (N=200, lmax=8, Dirac RA GMRES, 4t OpenMP)`: `4.22 s` (`3.09×` faster than `13.05 s` 1t), `503.1 MB` peak RSS.
- **Pre-`v0.1.0` milestone complete:** All planned roadmap items (`v0.0.33 → v0.0.42`) implemented, verified, tagged, and pushed on frozen `ABI v17`.

## v0.0.41
- **Binary wheel packaging (`pyproject.toml` `[tool.cibuildwheel]` + `.github/workflows/wheels.yml`):** Added `cibuildwheel` configuration for Python `3.11–3.13` (`manylinux_{x86_64,aarch64}` and `macosx_{arm64,x86_64}` hard gates; `win_amd64` best-effort) bundling `libgfortran`/`libgomp`/`libopenblas` via `auditwheel`/`delocate`.
- **Automated Releases, Nightly Evals & Versioned Docs:** Added `.github/workflows/release.yml` (automated GitHub Release notes on `v0.0.*` tags), `.github/workflows/nightly.yml` (daily `03:00 UTC` `pytest` + `evals.runner --fast`), and `mike` versioned-docs provider in `mkdocs.yml`.
- **Documentation refresh:** Updated `README.md` and `docs/index.md` for `v0.0.41` (`ABI v17` frozen, `PotentialCache`, DFT/KKR importers, `E2` quadrupole, matrix-free Dirac Rehr–Albers, 2-level OpenMP, `build_slab_emitters`, `fit_structure`, `E0–E9`).

## v0.0.40
- **Modular `< 650L` Fortran splits (`ABI v17` frozen, zero numerical drift):** Split `phagen_atomic.f90` (`2,223L`) into `phagen_atomic_{types,integrals,dirac,soldir,scf}.f90` + public entry `phagen_atomic.f90` (`227–578L` each), and split `phagen_scatter_dirac.f90` (`1,264L`) into `phagen_scatter_dirac_{nm,mag,irreg}.f90` + thin re-export facade `phagen_scatter_dirac.f90` (`23–507L` each).
- **`E9` 5-dataset experimental & canonical validation suite (`evals/e9_experimental.py`, wired into `evals/runner.py` as `E0–E9`):**
  - `Ag(001) 3d` PED vs frozen `Tests4MsSpec` (`pearson_r = 0.97447`, `r_pendry = 0.02031`, SHA-256 `3249b98e71f75fef`).
  - `bcc Fe L2,3` XMCD helicity/magnetization flip invariance (Chen 1995 ref, `fe_bcc_sprkkr.pot` SHA-256 `95ec2e664517c9d4`).
  - `Cu K-edge` `1s → 3d` `E2` pre-edge (`C4v` spread `0.0`, `sigma = 0.4375`).
  - `Cu(001)` LEED `I(V)` positive reflectivity (`10.19..45.63`).
  - `Au(001) 4f` relativistic SP-PED (`|P|_max = 0.4693`, Dirac RA vs `MI` `1.16e-15`).
- **Verified gates (`tests/test_v0040_features.py`):** `123/123` pytest pass; `E0–E9` + `20/20` legacy oracles PASS (`evals/reports/v0.0.40.json`); `ruff`/`pyright` 0 errors (`79` files); `mkdocs build --strict` in `0.49 s`; `v0.0.38` (`CI 6m8s`, `Docs 28s`) and `v0.0.39` (`CI 6m10s`, `Docs 27s`) green.

## v0.0.39
- **Slab emitter builder (`build_slab_emitters` in `src/msspec/cluster.py`):** Builds concentric flat-top hemispherical clusters (`z <= z_surf`, `||r - (x_e, y_e, z_surf)|| <= R`, `R >= d_emit + min_above_surface_ang`) for slab/surface calculations, applies IMFP layer weights `exp(-d_z / mfp_ang)`, deduplicates symmetry-equivalent emitter sites (combining multiplicities), and returns normalized `[(Cluster, weight), ...]`.
- **Frozen-potential R-factor fitter (`src/msspec/fit.py`):** Added `FitResult` and `fit_structure(...)` backed by `scipy.optimize.minimize` (single-emitter or weighted multi-emitter slab) reusing a frozen `TMatrixData` / `PotentialCache` across geometry evaluations with `r_pendry`, `r1`, `r2`, or `pearson_r`.
- **Exchange-split core-state MLDAD (`run_ped_dirac_exchange_split` in `src/msspec/ped.py`):** Models exchange/Zeeman-split core sublevels (e.g., Fe `3p`) and computes MLDAD asymmetry under magnetization reversal `M -> -M`.
- **Verified gates (`tests/test_v0039_features.py`, `ABI v17` frozen):** Flat-top hemisphere/IMFP/dedup invariants pass; `fit_structure` recovers displaced Cu2 bond length (`r_factor < 1e-3`); Fe `3p` MLDAD vanishes at `ΔE = 0` (`< 1e-15`) and reverses identically under `±ŷ` magnetization flip (`rtol=1e-12`); `121/121` pytest pass; `ruff`/`pyright` 0 errors (`77` files); `mkdocs build --strict` in `0.46 s`; `E0–E8` + `20/20` legacy oracles PASS (`evals/reports/v0.0.39.json`); `v0.0.37` GitHub Actions `CI` (`6m8s`) and `Docs` (`25 s`) green.

## v0.0.38
- **Static thread-safety audit & BLAS/OpenMP isolation:** Confirmed zero mutable module globals (`save`/`common`/`data`) across `fortran/` (only immutable parameters in `phagen_occ_data.f90` and `_Thread_local` error state in `spec_last_error.c`). Scoped `single_thread_blas()` in `src/msspec/_capi.py` to `user_api="blas"` so OpenMP teams run unconstrained without BLAS oversubscription.
- **Runtime thread control (`ABI v17` frozen, zero struct layout changes):** Added `msspec_set_num_threads` (using pure Fortran `!$` OpenMP sentinels, no `-cpp` required) in `fortran/c_api/spec_spectro_capi.f90`, exported `set_num_threads()` in `src/msspec/__init__.py`, wired `SolverConfig.num_threads` through the existing `msspec_solver_desc_t.num_threads` slot across `ped.py`, `xas.py`, `leed.py`, and `aed.py` (restoring the previous thread count on exit).
- **2-Level OpenMP parallelism:** Added Level-B OpenMP over unordered atom pairs (thread-local `y_local` + single critical merge, `reduction(.or.: had_err)`) in `fortran/propagator/spec_rehr_albers_dirac.f90`, and Level-A OpenMP over outgoing angles (`n_pts >= 32`) in `fortran/spectroscopies/spec_ped.f90` and `spec_ped_dirac.f90`.
- **Verified gates (`tests/test_v0038_features.py`):** 1 vs 4 OpenMP threads agree `< 1e-13` (scalar PED, Dirac PED, Dirac RA GMRES); `Au125 lmax = 6` Dirac RA GMRES scales `2.537 s (1t) → 1.443 s (2t, 1.76×) → 0.916 s (4t, 2.77×) → 0.885 s (8t, 2.87×)`; strict-debug (`-DMSSPEC_DEBUG_CHECKS=ON`, `MSSPEC_LIB_PATH`, `OMP_NUM_THREADS=4`) `2/2` pass; `ruff`/`pyright` 0 errors (`75` files); `mkdocs build --strict` in `0.45 s`.

## v0.0.37
- **Matrix-free hybrid Dirac Rehr–Albers propagator (`fortran/propagator/spec_rehr_albers_dirac.f90`, `ABI v17` frozen):** Added `compute_exact_pair_g_sc` (exact parity-split single-pair propagator matching `spec_propagator.f90`), `build_ra_factors` (contiguous `ld_l`/`ld_r` zero-copy buffers), and `apply_tg_dirac_ra_batch` combining near-field exact guard (`|k| r < max(2.0, 0.5 l_max)`) with pair symmetry, distance-adaptive separable Rehr–Albers far-field factorization + damping, and IMFP cutoff (`exp(-k_im r) <= 1e-10`). Never allocates dense `(N_tot, N_tot)` scalar or Dirac propagator matrices.
- **Matrix-free `Block-GMRES` integration (`fortran/solvers/spec_block_gmres.f90`):** Added `build_dirac_ra_multiblock_precond` and guarded every `apply_td_gd_batch` path (including the outer restart residual) with `use_ra`, plus a dynamic `~128 MB` Krylov basis cap so large heavy-atom Dirac clusters stay memory-bounded.
- **Verified gates (`tests/test_v0037_features.py`):** Fixed inverted imaginary wavevector sign in test fixtures (`k_im > 0`). Cu `N = 18, lmax = 3` Dirac RA GMRES vs dense `MI`: `rel_err = 2.997e-11` (near-field exact `< 1e-10`); `Au(001) 4f` `N = 200, lmax = 8, ra_cutoff = 3` completes in `13.05 s` at `406.9 MB` peak RSS (`< 512 MB`); strict-debug (`-DMSSPEC_DEBUG_CHECKS=ON`) `2/2` pass; `ruff`/`pyright` 0 errors (`74` files); `116/116` release pytest; `mkdocs build --strict` in `0.45 s`; `E0–E8` + `20/20` legacy oracles PASS (`evals/reports/v0.0.37.json`); `v0.0.36` GitHub Actions `CI` (`6m19s`) and `Docs` (`29 s`) green.

## v0.0.36
- **Versioned JSON/HDF5 serialization (`schema_version = 1`, `src/msspec/_io.py`):** Added `to_json`/`from_json` (`schema_version = 1` validation) on `PEDConfig`, `EIGConfig`, `XASConfig`, `LEEDConfig`, and `AEDConfig`; added `to_hdf5`/`from_hdf5` (`msspec_schema_version = 1`) on `EIGResult`, `XMCDSumRuleResult` (including `polarization_degree`), and `Cluster`; stamped `msspec_schema_version = 1` on `PEDResult`, `EnergyScanResult`, `XASResult`, `XMCDResult`, `LEEDResult`, and `SpinResolvedPotential`.
- **Scalar electric-quadrupole (`E2`) & `E1–E2` interference (`fortran/coupling/spec_quadrupole_scalar.f90`, `ABI v17` frozen):** Implemented exact rank-2 spherical-harmonic contraction with Gaunt integrals and `i * k_ph / 2` coupling prefactor (`Δl = 0, ±2`, `|Δm| ≤ 2`), wired into `spec_xas.f90` and `XASConfig` (`multipole`, `k_ph_dir_deg`, `quadrupole_rad`, `flip_k_ph`) via already-reserved `msspec_ped_desc_t.flags`/`rad_rel` slots (`bit0 = E2`, `bit1 = E2-only`, `bit2 = flip k_ph`).
- **Verified gates:** `ruff`/`pyright` 0 errors (`73` files), `113/113` release pytest (`88%` cov, `61 s`), strict-debug `6/6` (`0.12 s`), `1s → 3d` pre-edge `E2` `C4v` modulation (`s0 = s90 = s180` to `1e-12`), odd chiral circular-pol `E1–E2` (XNCD) reversal under `k_ph → -k_ph` (`< 1e-13`), `mkdocs build --strict` in `0.47 s`, `E0–E8` + `20/20` legacy oracles (`evals/reports/v0.0.36.json`).

## v0.0.35
- **External DFT/KKR spin-resolved potential importers (`src/msspec/importers.py`):** Added `import_sprkkr_pot` (SPR-KKR `.pot`, `V_UP/V_DN` or `V_AVG/B_XC`, `V`/`RV` modes), `import_qe_ppx` (Quantum ESPRESSO `pp.x` `.cube` with periodic minimum-image spherical averaging + optional radial LSDA `B_xc`), `import_vasp_locpot_chgcar` (VASP `LOCPOT` eV → Ry + optional `CHGCAR`), `verify_fixture_sha256`, `apply_z_plus_1_core_hole` (Yukawa-screened equivalent-core shift continuous at `R_MT`), and `apply_radial_hl_overlay` (Hedin–Lundqvist self-energy + inelastic broadening), backed by SHA-256-pinned fixtures in `tests/fixtures/`.
- **Full relativistic `(P_c, Q_c)` dipole radial integrals (`ABI v17` frozen, ZERO ABI bump):** Added optional Desclaux small component `cwf_small` output to `phagen_atom_core_wf` (`fortran/potential/phagen_atomic.f90`); stored normalized `rpix_rel_p`/`rpix_rel_q` on `mt_context_t` (`phagen_driver.f90`, leaving legacy `rpix` untouched for bit-exact `E2` parity); added `phagen_eval_dirac_rad_rel_from_ctx` + `msspec_mt_context_eval_dirac_rad_rel` computing 4-slot $\kappa_f$-resolved $\int [P_c P_{\kappa_f} + \sqrt{c^{-2}} Q_c Q_{\kappa_f}] r\,\mathrm{d}r$; wired `rad_rel` through the already-reserved `msspec_ped_desc_t.{rad_rel, rad_rel_len}` slots into `spec_xas_dirac.f90`, `PotentialCache.eval_dirac_rad_rel`, and `run_xas_dirac_point`.
- **Debug-caught Fortran short-circuit fix:** Replaced unguarded `allocated(req%rad_rel) .and. size(req%rad_rel)` in `spec_xas_dirac.f90` with nested `use_rad_rel` check (caught by `-DMSSPEC_DEBUG_CHECKS=ON`).
- **Verified gates:** `ruff`/`pyright` 0 errors, `109/109` release pytest (`87%` cov, `eig.py` `100%`), strict-debug `6/6` in `1.60 s`, `E0–E8` + `20/20` legacy oracles PASS (`evals/reports/v0.0.35.json`), `mkdocs build --strict` in `1.48 s`, `v0.0.34` GitHub Actions `CI` (`4m34s`) and `Docs` (`57 s`) both GREEN.

## v0.0.34
- **Single atomic C ABI `v17` bump (frozen through `v0.1.0`):** Added field-0 `struct_size` validation to all 7 `bind(C)` descriptor structs (`cluster=72B`, `tmatrix=56B`, `solver=96B`, `ped=192B`, `phagen=168B`, `ext_pot=120B`, `eig=32B`), reserved future slots (`solver.num_threads`, `ped.{rad_rel_len, flags, rad_rel}`, `phagen.flags`, `ext_pot.flags`), and added `msspec_capi_struct_sizes` + `tests/test_capi_layout.py` byte-for-byte parity checks.
- **Thread-local error diagnostics (`fortran/c_api/spec_last_error.c`):** Pure ISO C11 `_Thread_local` error buffer (`0` bytes added to shared `.bss`, still `16 B`; `260 B` in `.tbss`), exposed via `msspec_last_error` / `get_last_error` / `raise_for_capi_error` and populated on every C API entry/error.
- **Split C API & unified MsSpec convention:** Replaced `spec_ped_capi.f90` with `spec_spectro_capi.f90` and `spec_phagen_capi.f90`; unified magnetic rotation to `+phi_m_rad` and moved all propagation conjugations (`k_im`, `tl`, `tl_kappa`, native `rad`/`irreg`, `t_mat_mag`, `irreg_mag`) into Fortran, eliminating every caller `np.conj(...)` from `src/msspec/phagen.py` and `src/msspec/potential.py`.
- **Two-stage `mt_context_t` & `PotentialCache`:** Split `phagen_driver.f90` into energy-independent muffin-tin construction (`phagen_build_mt_context`) and fast per-energy evaluation (`phagen_eval_{scalar,dirac}_from_ctx`), exposed via `PotentialCache` context manager (`weakref.finalize` cleanup) and wired into `scan_energy`, `run_xas`, and `run_xmcd` (`2.68–2.99×` faster on 10–30-point scans, `< 1e-14` parity vs one-shot).
- **Native below-vacuum Dirac (`E_k <= 0`) & Block-Arnoldi `EIG`:** Enabled smooth `e_kin_ry <= 0` evaluation whenever `|E - v_con| > 1e-12`, and added restarted Block-Arnoldi (`spectral_radius_arnoldi`, two-pass Kahan-Parlett MGS + `zgeev`, descriptor-based `msspec_eig_spectral_radius`) matching dense eigenvalues `< 1e-8` on high-symmetry clusters.
- **Language-scoped strict builds:** Scoped `-std=f2008` strictly to Fortran and added `-std=c11 -Wall -Wextra -Werror` for C in `CMakeLists.txt` (`build_debug`, `build_asan`, release all zero warnings).
- **Verified gates:** `ruff`/`pyright` 0 errors, `105/105` release pytest (`88%` cov), strict-debug `28/28`, `ASan+UBSan` `23/23`, `E0–E8` + `20/20` legacy oracles PASS (`evals/reports/v0.0.34.json`), `mkdocs build --strict` in `2.34 s`.

## v0.0.33
- **Fixed P0 `18×` artificial `e_photon` ramp in XAS/XMCD:** Added `edge_binding_energy()` (`src/msspec/data.py`) and defaulted `e_photon = max(E_edge(Z, level) + E_k, 1.0)` when `photon_energy_ev is None` (`src/msspec/xas.py`), restoring physically consistent white-line-to-tail decay and positive `r` across all sum-rule modes (`none`, `combined`, `separate_edges`, `baseline`).
- **XMCD `continuum_baseline` & magnetic dipole `<T_z>`:** Extended `XMCDSumRuleResult` with `t_z_mu_b` and `m_spin_mu_b = m_spin_eff_mu_b - 7 * t_z_mu_b`, and added `continuum_baseline` / `step_edge_mode="baseline"` in `src/msspec/xmcd.py`.
- **Per-label `SitePotential` & per-site `mag_direction_deg`:** Added `Cluster.site_labels` (`src/msspec/cluster.py`) and `dict[str, tuple[float, float]]` support in `MuffinTinConfig.mag_direction_deg` (`config.py`, `potential.py`, `phagen.py`), verified by inversion-symmetric AFM dimer XMCD cancellation (`< 1e-13`).
- **Right full-cluster multi-block Jacobi preconditioned `Block-GMRES` (`fortran/solvers/spec_block_gmres.f90`):** Activated `spec_basis.f90` (`BASIS_SCALAR` & `BASIS_DIRAC`), partitioned all atoms into disjoint spatial LU blocks (`M_b = (I - TG)_{S_b,S_b}`), added incremental Givens QR tracking and flexible `max_basis = 2048`, and always executes the true residual check (including single-block direct solves). Eliminates the `ierr = 4` stall on the unitary bcc Fe `3d` white line at `N = 51` (`0.5–15 eV`, `err = 3.7e-13 .. 2.9e-12` vs `MI`, `0` `ierr = 4`; `1.82 s/solve`). Enabled scalar `MSAlgorithm.GMRES` across `run_ped`, `run_xas_point`, and `run_aed` (`< 1e-10` vs `MI`).
- **Architecture & CI cleanup (`ABI v16` unchanged, `msspec.__all__` unchanged):** Extracted `fortran/core/spec_geometry.f90` across all 6 spectroscopy modules; split Python internals into `_common.py`, `vibrations.py`, `ped_scans.py`, and `xmcd.py`; stripped Fortran compilation from `docs` CI workflows (`< 60 s` target); committed `uv.lock`; added `pytest-cov` (`87%` coverage); and moved wall-clock scaling assertion to `@pytest.mark.benchmark`.

## v0.0.32
- Added external spin-resolved potential interface (**C ABI `v16`**): `msspec_ext_pot_desc_t`, `phagen_compute_dirac_from_potential` (`fortran/single_site/phagen_driver.f90`), `msspec_phagen_compute_dirac_from_potential` (`spec_ped_capi.f90`), `pack_ext_pot_desc` (`_capi.py`), and Python API `SitePotential`, `SpinResolvedPotential` (with HDF5 I/O), and `compute_dirac_tmatrix_from_potential` (`src/msspec/potential.py`).
- Added self-consistent spin-polarized `3d` white-line potential builder `build_scf_3d_potential()` using the full `18×18` Clebsch–Gordan spin-projection over the exact unitary `S_d = I - 2i T_d` Wigner–Smith partial DOS (`Q = +i S^† dS/dE`), converging Fe (`m_spin = 2.201 μ_B`, `n_h = 3.39`, `E_F = 5.96 eV`, `Δ_ex = 0.80 eV`) in `13` iterations.
- Extended `run_xmcd(..., potential=..., energy_reference="fermi")` in `src/msspec/xas.py` and added `evals/benchmark_xmcd_chen1995.py` + `tests/test_external_potential_xmcd.py`.
- Verified bcc `Fe(001)` white-line `L2,3` XMCD (`0.25..18.0 eV` above `E_F`, `lmax = 3`, exact Dirac `MI`, `0` negative-XAS warnings, `flip err = 1.04e-15`): flat cumulative `p/q` white-line plateaus from `6..15 eV` and cluster-stable `m_orb / m_spin_eff` = `+0.0282` (`N=9`), `+0.0314` (`N=27`), `+0.0286` (`N=51`) vs Chen et al. (*PRL* **75**, 152 (1995), `+0.043`).

## v0.0.31
- Added large-cluster bcc `Fe(001)` magnetic XMCD sum-rule convergence study (`evals/benchmark_xmcd_convergence.py`, `evals/reports/v0.0.31_xmcd_convergence.{json,png}`) across `O_h`-symmetric spheres `N = 9, 15, 27, 51, 59` (`lmax = 4`), angular-momentum cutoffs `lmax = 3, 4, 5` at `N = 51`, and `HL_COMPLEX` (`irreg_mag`) comparison over `1..35 eV` (`18` points, radial LSDA `2.2 μ_B`, `Block-GMRES`).
  - Cluster-size convergence (`lmax = 4`, `HL_REAL`): `L3` rel `L2` vs `N = 59` drops monotonically `0.637 → 0.561 → 0.472 → 0.304` (`N = 9 → 51`; `L2` edge `0.579 → 0.255`), wall time `5.2 → 105.4 s`.
  - Angular-momentum convergence (`N = 51`, `HL_REAL`): `lmax = 3 → 4` reduces `L3` rel `L2` vs `lmax = 5` from `0.156` to `0.053` (`L2` edge `0.136 → 0.044`).
  - `HL_COMPLEX` (`irreg_mag`) at `N = 51, lmax = 4` (`49.4 s`): **0** negative-XAS warnings and strictly positive cross sections (`min σ = 9.29e-5`) across all `18` energies `1..35 eV`.
  - Sum-rule sensitivity vs Chen et al. (*PRL* **75**, 152 (1995), `m_orb / m_spin = 0.043`): cumulative `p(E_max)` peaks at `21–23 eV` and approaches zero near `35 eV` (absent localized exchange-split `3d` white-line states), causing large sign/amplitude swings in `m_orb / m_spin_eff` (`+0.259` at `N = 51, lmax = 4` vs `+0.041` at `N = 59, lmax = 4` and `-0.383` at `N = 51, lmax = 5`).
- Added `test_large_cluster_bcc_fe_n51_lmax4_xmcd_convergence()` in `tests/test_lsda_and_sum_rules.py`.
- Housekeeping: updated remaining `8 B` static-BSS references in `README.md` and `docs/index.md` to match the measured `16 B` reported by `E6`, and bumped version to `0.0.31`.

## v0.0.30
- Implemented the spin-polarized irregular single-site radial Green's function for magnetic Dirac (`B_xc != 0`) scattering: added `solve_dirac_mag_irreg_1ch`, `solve_dirac_mag_irreg_2ch` (with `W(sol, i)` Wronskian matrix), and `compute_dirac_mag_irreg_site` (symmetrized `-(1/pi)*(I_>(1,2)+I_>(2,1))` rotated via `rotate_dirac_tmatrix`) in `fortran/single_site/phagen_scatter_dirac.f90`.
- Wired optional `irreg_mag_out` through `phagen_compute_dirac_magnetic` (`phagen_driver.f90`), `msspec_phagen_compute_dirac` (`spec_ped_capi.f90`), `DiracTMatrixData.irreg_mag` (`phagen_bridge.py`), `phagen.py`, and `xas.py` into `spec_xas_dirac.f90` (keeping the Hermitian fallback when `irreg_mag` is omitted).
- Verified positive-definite `Im_H(irreg_mag)` across `2..150 eV` (`HL_REAL` & `HL_COMPLEX`, `B_xc = 1.0 eV`), strictly positive bcc `Fe(001)` `L2,3` radial LSDA `HL_COMPLEX` `XMCD` across `2..150 eV` with **zero** negative-XAS warnings and exact `±m` flip antisymmetry (`≤ 2.8e-16`), and non-collinear `(theta_m, phi_m)` rotation invariance.
- Refreshed `v0.0.30_dirac_validation.{json,png}`, `evals/reports/v0.0.30.json`, docs, and `examples/quickstart.ipynb`.

## v0.0.29
- Bumped C ABI `14 -> 15` (`spec_capi_types.f90`, `spec_math_capi.f90`, `include/msspec_capi.h`, `src/msspec/_capi.py`) with nullable `cos_fwd`, `cos_bwd`, `ra_cutoff_atom`, `ra_cutoff_damping`, `mt_radius_ang`, `mt_radius_scale`, and `irreg_mag` descriptor fields.
- Wired all previously fail-fast (`NotImplementedError`) options: `Cluster.{mt_radius, mt_radius_scale}` (clamped at `0.95 * d_NN`), `Cluster.{forward_angle, backward_angle}` (scalar, Dirac, and `AED`), `Cluster.ra_cutoff` & `SolverConfig.ra_cutoff_damping` (`PED`, `AED`, `XAS`), `DetectorConfig.average_sampling` (`low`/`medium`/`high` = 7/19/37 concentric-ring Gaussian quadrature, including Dirac spin-polarization weighting), and `VibrationalConfig.{vibration_scaling, mode='averaged_tl'}` (exact Pendry/MsSpec `DWSPH` convolution via `average_tmatrix_debye_waller()`).
- Added `AEDConfig.vibrations`, `tests/test_all_options_wired.py`, and upgraded GitHub Actions to Node 24 (`astral-sh/setup-uv@v10`, `actions/upload-pages-artifact@v5`, `actions/deploy-pages@v5`).

## v0.0.28
- Wired `MuffinTinConfig.hydrogen_radius_ang` for `Z = 1` atoms through `phagen_muffin_tin.f90`, `phagen_driver.f90`, and `spec_ped_capi.f90` (clamped at `0.95 * d_NN`; non-hydrogen `E2` 20/20 parity untouched).
- Wired `TMatrixConfig.max_tl` and `TMatrixConfig.tl_threshold` truncation via `_apply_tmatrix_truncation` across scalar, Dirac, and magnetic Dirac `phagen` pipelines (preserving `>= li + 1` on the absorber and zeroing truncated tail entries).
- Added `debye_mean_square_displacement()` (`src/msspec/config.py`, exported from `msspec`) and wired `VibrationalConfig.use_debye_model` into `run_ped` and `run_ped_dirac` (`Z = 0` yields `0.0`; exact zero-point `1/4` at `T = 0 K`).
- Updated `validate_supported_options()` to accept all four newly wired options while continuing to fail fast on remaining unwired fields; added `tests/test_horizon2_features.py` and refreshed `v0.0.28_dirac_validation.{json,png}` and `evals/reports/v0.0.28.json`.

## v0.0.27
- Implemented exact single-site irregular radial Green's function solvers (`solve_irreg_radial_scalar` in `phagen_scatter_scalar.f90`, `solve_dirac_irreg_kappa` in `phagen_scatter_dirac.f90`, and `irreg_out(2)` integrals in `phagen_driver.f90`), preserving `rad_out(1:5)` identically for `E2` 20/20 parity.
- Upgraded `spec_xas.f90` and non-magnetic `spec_xas_dirac.f90` to the exact single-site + complex-symmetric MS optical theorem when `irreg_{minus,plus}` are provided (eliminating negative low-energy `HL_COMPLEX` XAS cross sections across `5..150 eV` with zero warnings; magnetic Dirac keeps the Hermitian contraction since non-magnetic `irreg` does not split `m_s = ±1/2`).
- Verified exact `HL_REAL` optical-theorem parity (`Cu 2p` Dirac `d5/2`: `1.3e-9..4.2e-9`, `s1/2`: `4.9e-8..8.6e-8`; scalar `d`: `6.1e-6..7.1e-5`) and `E8` (`xas_nr_limit_rel_err = 6.3e-16`).

## v0.0.26
- Replaced 40-argument positional C ABI signatures with 5 `bind(C)` 8-byte-aligned descriptor structs (`msspec_cluster_desc_t`, `msspec_tmatrix_desc_t`, `msspec_solver_desc_t`, `msspec_ped_desc_t`, `msspec_phagen_desc_t`) in `fortran/c_api/spec_capi_types.f90` and bumped C ABI to **`v14`**.
- Unified magnetic and non-magnetic Dirac C entry points via nullable pointers and added `pack_*_desc` helpers in `src/msspec/_capi.py`, shrinking `spec_ped_capi.f90` from `1,036` to `~420` lines.
- Added `irreg_{minus,plus}` and `hydrogen_radius_ang` descriptor fields ahead of `v0.0.27–v0.0.28`.

## v0.0.25
- Generated and committed `uv.lock` for reproducible dependency resolution and enabled `astral-sh/setup-uv@v6` caching (`actions/checkout@v5`) across `.github/workflows/ci.yml` and `.github/workflows/docs.yml`.
- Expanded CI to a Python `3.11 / 3.12 / 3.13` test matrix (strict debug build on `3.11`), preserved `test-asan-ubsan`, `evals-ci`, `lint-and-typecheck`, and `docs`, and added an automated `examples/quickstart.ipynb` execution gate (`MPLBACKEND=Agg`).
- Fixed `examples/quickstart.ipynb` (`bulk("Si", "diamond", a=5.43, cubic=True)`, `max_iter=1000` for `EIGConfig`), added result `.plot()` smoke tests and multi-emitter/energy-scan consistency tests, and refreshed `v0.0.25_dirac_validation.{json,png}` and `evals/reports/v0.0.25.json`.

## v0.0.24
- Precomputed compact sparse Clebsch–Gordan lookup tables and hoisted workspace buffers out of `apply_td_gd_batch`, passed contiguous `ld_r` to `orthonormalize_block_mgs`, and filtered active RHS columns in `solve_tau_dirac_se_re` (`N = 38` Dirac `GMRES` `1.006 -> 0.952 s`, `SE` `0.328 -> 0.168 s`, `1.95×` faster).
- Exploited inversion/time-reversal symmetry ($G^{jk}_{\ell_j,-m_j;\,\ell_k,-m_k} = (-1)^{\ell_j+\ell_k+m_j+m_k} G^{kj}_{\ell_k,m_k;\,\ell_j,m_j}$) in `build_tg_matrix` to halve pair-geometry, Hankel, and Gauss–Legendre assembly work (verified `E3` and `E4` 20/20 parity).
- Cached Rehr–Albers pair geometry (`pref`, `hlm`, `e_phi`, Wigner-`d`) across scattering orders `n_scat >= 2` within a `128 MB` / `N <= 64` memory guard.
- Unified `PI`, `FOUR_PI`, and `phagen`-parity constants in `fortran/core/spec_constants.f90` without regressing `E2` 20/20 parity.
- Added `validate_supported_options(cluster, config)` in `src/msspec/config.py` (wired into all `ped`, `xas`, `leed`, `aed`, and `phagen` entry points) to fail fast with `NotImplementedError` on non-default unwired fields.

## v0.0.23
- Fixed restarted Block-`GMRES` `y_sol` zeroing, inner exit guard before `k_cols` increment, column-equilibrated RHS scaling with per-column relative MGS deflation thresholds, and removed the silent `restart_m <= 12` clamp (keeping the `640`-column basis cap).
- Added `lmax_abs` and `nch_f_eff` bounds guards in `spec_ped_dirac.f90` and `spec_xas_dirac.f90` (preventing out-of-bounds reads when `lmaxt < li + 1`), and clarified `wt_i = 1.0_wp` in `spec_ped_dirac.f90`.
- Restricted radial LSDA `b_hs` interpolation in `phagen_compute_dirac_magnetic` to strictly interior knots (`r_hs <= r_mt`) to eliminate Gibbs overshoot across the `R_MT` step, and replaced `(cri/ramf)**2 + sqrt` with branch-cut-free `(cri/ramf) * sqrt(k_rel / PI)` in Dirac `phagen` drivers (scalar `phagen_compute` untouched).
- Switched `XASConfig.tmatrix` default to `ExchangeCorrelation.HEDIN_LUNDQVIST_REAL`, emitted `UserWarning` on negative `sigma`/`sigma0` in `run_xas_point`/`run_xas_dirac_point`, and added `step_edge_mode` (`"auto" | "combined" | "separate_edges" | "none"`) to `xmcd_sum_rules`.
- Upgraded `evals/validate_dirac_experimental.py` to compute a separate `4f5/2` Dirac T-matrix and evaluate bcc `Fe(001)` `L2,3` radial LSDA XMCD at near-edge `2..22 eV` with `HL_REAL` and core-hole broadening (`0.4`/`0.8 eV`).

## v0.0.22
- Replaced single-vector Dirac `GMRES(m)` with true restarted **Block-`GMRES`** in `fortran/propagator/spec_propagator_dirac.f90`: cache-friendly column-major `apply_td_gd_batch`, dipole-active RHS column filtering (`lf1`, `istep_lf`), two-pass Kahan–Parlett block MGS via BLAS-3 `zgemm` with rank-revealing column deflation, and periodic LAPACK `zgels` least-squares solves.
- Beats dense Dirac `MI` wall time on large clusters (`N = 34`: `0.695 s` vs `0.764 s`, `1.10×`; `N = 38`: `0.866 s` vs `1.017 s`, `1.17×`) with `4.0×` less propagator memory and `< 3.2e-11` relative error (`7.2e-16` on radial LSDA `Fe`).
- Added `tests/test_dirac_scaling.py` and upgraded `evals/validate_dirac_experimental.py` to `v0.0.22_dirac_validation.{json,png}` (radial LSDA `Fe L2,3` XMCD + sum rules, `N = 9..38` Block-`GMRES` scaling).

## v0.0.21
- Added radial LSDA exchange-correlation magnetic field `B_xc(r)` (`compute_lsda_bxc_radial` in `fortran/potential/phagen_xc.f90`): spin-polarized Dirac–Slater exchange + Gunnarsson–Lundqvist (1976) correlation with smooth valence-localized spin density, `|zeta| <= 0.99` clamping, exact odd symmetry in site moment `m`, and zero field outside `R_MT`.
- Wired `b_xc_mode` (`0 = uniform`, `1 = radial_lsda`) into `phagen_compute_dirac_magnetic`, exported `msspec_lsda_bxc_profile`, and bumped C ABI to **`v13`**.
- Added `MuffinTinConfig.magnetic_moments_mu_b` (mutually exclusive with `b_xc_ev`), `compute_lsda_bxc_profile()`, `XMCDSumRuleResult`, and `xmcd_sum_rules()` (Thole–Carra–Chen `L2,3` sum rules) in `src/msspec/xas.py` (exported in `src/msspec/__init__.py`).
- Added `tests/test_lsda_and_sum_rules.py` (verifying analytical Lorentzian recovery of Chen et al. 1995 `Fe`: `1.98 μ_B`, `0.085 μ_B`, `m_orb/m_spin = 0.043`) and extended Tier `E8` with radial LSDA `Fe` XMCD + sum-rule checks (`lsda_xmcd_flip_rel_err = 4.27e-16`).

## v0.0.20
- Upgraded `evals/validate_dirac_experimental.py` with symmetric subsurface `Au(001)` (`N = 38`, `C4v`) and `Pt(111)` (`N = 40`, `C3v`) clusters and published literature references (Heinzmann & Dil, *J. Phys.: Condens. Matter* **24**, 173001 (2012); Chen et al., *Phys. Rev. Lett.* **75**, 152 (1995)).
- Verified forward-focusing peak alignment and Fano spin polarization:
  - `Au(001)` `4f` (`E_k = 800 eV`, `lmax = 10`, `[100]` azimuth): peak at `46.0°` vs `[101]` at `45.0°`, Fano ratio `-0.6945`, helicity reversal `2.98e-15`.
  - `Pt(111)` `4f` (`E_k = 600 eV`, `lmax = 9`, `[11-2]` azimuth): peak at `35.0°` vs `[110]` at `35.26°`, Fano ratio `-0.8326`, helicity reversal `3.86e-15`.
- Added `tests/test_dirac_validation.py`.

## v0.0.19
- Deep swarm audit remediation across Fortran kernels, C ABI, Python API, evaluation gates, docs, and CI:
  - **Fortran physics & numerical safety:** Fixed Dirac `atan2` branch handling, `pol_c` `kind=wp` precision, continuous grazing-angle and `z_surf` attenuation guards, `zgemv` `intent(inout)` annotations, `phagen_atom_core_wf` array indexing, spherical Bessel `sin(x)=0` / `cshf2` edge cases, empty-sphere (`Z=0`) and XC potential guards, and explicit `GMRES` non-convergence error reporting.
  - **C ABI validation:** Hardened `spec_ped_capi.f90` / `spec_math_capi.f90` output zeroing on early error returns, `ierr /= MSSPEC_OK` checks before unpacking complex results, and `lmax`/`absorber_idx`/`atom_type` bounds validation.
  - **Python API & data fixes:** Unified `ipotc: int | None = None` auto-selection across scan helpers, preserved spin observables in `EnergyScanResult` HDF5 round-trips and `run_ped_multi_emitter`, and corrected the Au (`Z=79`) `L2` binding energy entry in `src/msspec/data.py`.
  - **Evaluation gates:** Hardened `E3` (`EIGResult.converged`), `E5` (current `VmRSS` leak check), `E6` (`build_*` / cache exclusions), and `E7` (strict oracle checks for zero-signal and ledger entries).
  - **Licensing, docs & CI:** Added standard GPL-3.0 `LICENSE`, updated `README.md`, `docs/index.md`, `docs/api.md`, `docs/tutorial.md` (§10 Dirac `SP-PED`/`GMRES`/`XMCD`), `examples/quickstart.ipynb`, `mkdocs.yml`, `.gitignore` (`build_debug/`, `build_asan/`), and `.github/workflows/ci.yml` (`enable-cache: false` on `setup-uv`, removed dead `-k` filter, added `test-asan-ubsan` job).

## v0.0.18
- Added relativistic validation benchmark suite and 4-panel figure (`evals/validate_dirac_experimental.py`, `evals/reports/v0.0.18_dirac_validation.{json,png}`): `Au(001)` `4f7/2`/`4f5/2` `SP-PED` Fano polarization & helicity reversal, ferromagnetic bcc `Fe(001)` `L2,3` `XMCD` opposite-sign dichroism, and `Au(001)` Dirac `MI`/`GMRES`/`SE` scaling (`N = 5, 13, 25`).
- Verified all `52/52` tests pass across release, strict debug (`-fcheck=all -finit-real=snan -ffpe-trap`), and `ASan + UBSan`; full `E0–E8` + 20 oracles PASS.

## v0.0.17
- Added spin-polarized / magnetic Dirac scattering with local exchange field `B_xc` and arbitrary non-collinear magnetization directions `(theta_m, phi_m)`: `sigma_z_matrix_element`, 1- and 2-channel coupled radial Dirac RK4 (`solve_dirac_mag_1ch`, `solve_dirac_mag_2ch`, `solve_dirac_magnetic_site`), unitary Wigner-`d` + `SU(2)` rotation (`rotate_dirac_tmatrix`), and `phagen_compute_dirac_magnetic`.
- Upgraded radial Dirac matching across all channels to continuous Dirac spinor `(P, Q)` matching on the external (`B_xc = 0, V = V_con`) side: generalized matrix optical theorem `1.33e-15` even for hard step potentials.
- Extended `spec_propagator_dirac.f90`, `spec_ped_dirac.f90`, and `spec_xas_dirac.f90` for full site-block magnetic T-matrices across `MI`, `SE`, `RE`, and `GMRES`.
- Bumped C ABI to `v12` (`msspec_dirac_magnetic_tmatrix`, `msspec_phagen_compute_dirac_magnetic`, `msspec_ped_dirac_mag_scan`, `msspec_xas_dirac_mag_point`); added `MuffinTinConfig.{b_xc_ev, mag_direction_deg}`, `XMCDResult`, `run_xmcd`, `tests/test_dirac_magnetic.py`, and magnetic Tier `E8` checks.

## v0.0.16
- Added iterative relativistic solvers in `spec_propagator_dirac.f90` using the sparse orthogonal Clebsch–Gordan transform over the 4×-smaller scalar propagator `G_sc`: `apply_td_gd_batch`, `solve_tau_dirac_se_re` (`SE`/`RE` modes `0..5`), and restarted `GMRES(m)` with two-pass Kahan–Parlett MGS (`solve_tau_dirac_gmres`).
- Added `MSAlgorithm.GMRES` (`gmres_restart`, `gmres_tol`), bumped C ABI to `v11`, and verified `Dirac-GMRES ↔ MI` (`2.84e-14`) and `Dirac-SE ↔ MI` (`1.87e-15`) plus `Au(001)` `N = 25, lmax = 5` scaling.

## v0.0.15
- Added Layer 3–6 non-magnetic full Dirac (spin-orbit) multiple-scattering propagator (`fortran/propagator/spec_propagator_dirac.f90`), relativistic E1 coupling (`fortran/coupling/spec_dipole_dirac.f90`), spin-resolved `PED`/`SP-PED` returning `spin_up`, `spin_down`, and 3D spin polarization `P = (Px, Py, Pz)` (`fortran/spectroscopies/spec_ped_dirac.f90`), and `j_i`-resolved Dirac dipole `XAS` (`fortran/spectroscopies/spec_xas_dirac.f90`).
- Bumped C ABI to `v10` with `msspec_ped_dirac_scan` and `msspec_xas_dirac_point`.
- Extended `MuffinTinConfig.relativistic_mode` with `"dirac"`, added optional `spin_up`/`spin_down`/`spin_polarization` to `PEDResult` (backward-compatible, preserved in `broaden()` and HDF5 round-trips), and added `run_ped_dirac`, `run_ped_dirac_from_atoms`, `run_xas_dirac_point`, and auto-dispatch in `run_ped_from_atoms` and `run_xas`.
- Added Tier `E8` (`evals/e8_dirac_spin_orbit.py`, wired into `evals/runner.py` and CI) and `tests/test_dirac_spectro.py` verifying CG unitarity, optical theorem per `κ`, exact `c → ∞` reduction and subshell additivity (`p1/2 + p3/2 = p`), heavy-atom `Au 2p3/2` Fano helicity reversal, and `C4` symmetry.

## v0.0.14
- Added Layer 0–2 relativistic core: exact `(κ, μ)` Clebsch–Gordan spin-angular algebra (`fortran/core/spec_spin_angular.f90`), `basis_t` descriptor (`fortran/basis/spec_basis.f90`), coupled 2×2 radial Dirac RK4 solver in Rydberg atomic units (`fortran/single_site/phagen_scatter_dirac.f90`), `phagen_compute_dirac`, `ABI v9` (`msspec_cg_matrix`, `msspec_dirac_phase_shifts`, `msspec_phagen_compute_dirac`), `DiracTMatrixData`, and `tests/test_dirac_core.py`.

## v0.0.13
- Reorganized `fortran/` into 8 layers (0–7, 9 directories: `core/`, `basis/`, `potential/`, `single_site/`, `propagator/`, `solvers/`, `coupling/`, `spectroscopies/`, `c_api/`) and extracted `fortran/coupling/spec_dipole_scalar.f90` from `spec_ped.f90`.
- Renamed `phagen_scatter_f90.f90` to `phagen_scatter_scalar.f90` for clarity alongside `phagen_scatter_dirac.f90` (the Fortran `module` name remains `phagen_scatter_f90`).

## v0.0.12
- Verified all `42/42` tests pass under `ASan + UBSan` (`-DMSSPEC_SANITIZERS=ON`, zero memory errors or UB).
- Added `test_seteqs_noproto_false_preserves_cu001_symmetry` verifying `noproto=False` preserves exact 4-fold `Cu(001)` T-matrix symmetry (`< 1e-12`) under `1e-14 Å` coordinate jitter while keeping legacy `grpnei` parity (`tl-sr.dat` `7.4e-7`).
- Added real experimental validation ([evals/validate_experimental.py](evals/validate_experimental.py), `v0.0.12_experimental_validation.png`):
  - `Ag(001)` `Ag 3d5/2` 2D XPD (Liang et al., *J. Appl. Cryst.* 51, 935, 2018; `1,924` pixels, `RA order=1`, `R = 5.5 Å`): `R_a = 0.5696`, `r = 0.4661`, `φ₀ = 38.0°` (note: an earlier draft figure of `r = 0.945 vs Conv_EYE reference` was removed because it is not stored in `evals/reports/v0.0.12_experimental.json`).
  - `Sb/Ag(111)` `Sb 4d` LEPD (Cruguel, Natoli et al., *PRB* 55, R16061, 1997; `MI`, `N = 53`): `80 eV` `R_a = 0.1708, r = 0.6964`; `90 eV` `R_a = 0.0048, r = 0.9907`.
- Added GitHub Pages deployment workflow (`.github/workflows/docs.yml`) for `MkDocs Material` documentation.

## v0.0.11
- Added permanent 5-pillar Tier `E7` evaluation suite (`evals/e7_differential_matrix.py`, `evals/e7_precision_and_analytic.py`, `evals/matrix/`, `evals/KNOWN_LEGACY_BUGS.json`) and metamorphic/Hypothesis fuzz suite (`tests/test_metamorphic.py`).
- Fixed 4 real bugs uncovered by `E7` and `Hypothesis`:
  - `spec_ped.f90`: circular polarization (`ipol = ±2`) collapsed to linear; fixed to complex `(e_p ± i e_s)/sqrt(2)`.
  - `phagen_muffin_tin.f90`: hardcoded `ovlf = 0.0_wp` ignored `ovlpfac`.
  - `src/msspec/ped.py`: `run_ped_from_atoms` now defaults `ipotc = None` → `0` for real XC potentials (enabling Seah–Dench inelastic damping) and `1` for complex XC.
  - `phagen_driver.f90`: skipped forbidden `l = 0 → l = 0` electric quadrupole (`E2`) transition.
- Hardened `MSSPEC_DEBUG_CHECKS=ON` with `-finit-real=snan -finit-integer=-999999999` and added optional `MSSPEC_SANITIZERS=ON` (`-fsanitize=address,undefined`).
- Logged 12 confirmed legacy MsSpec bugs/limitations (`LEG-001`..`LEG-012`) in `evals/KNOWN_LEGACY_BUGS.json`, including silent zeroing of `source_phi_deg` in legacy `PHDDIF_MI`, `eV` treated as `Ry` for `gamma`, ignored `ionicity` card, `O 1s / Cu(001)` all-zero output, and timeouts on real Hedin–Lundqvist / Dirac–Hara.
- Wired `E7` into `evals/runner.py` (`--fast`/`--full`) and `.github/workflows/ci.yml`.

## v0.0.10
- Added GitHub Actions CI workflow (`.github/workflows/ci.yml`), `.pre-commit-config.yaml`, `CHANGELOG.md`, and `CONTRIBUTING.md`.
- Added verified executable tutorial notebook `examples/quickstart.ipynb` covering `PED`, `PhD`, Rehr–Albers, `XAS`, `LEED`, `AED`, `EIG`, `RFACTOR`, and empty-sphere packing.
- Updated `README.md`, `docs/index.md`, `docs/api.md`, and `docs/tutorial.md`.

## v0.0.9
- Added pure Fortran 2008+ dipole `XAS`/`XANES`/`EXAFS` (`spec_xas.f90`, `msspec.xas`), elastic `LEED` (`spec_leed.f90`, `msspec.leed`), and Auger electron diffraction `AED` (`spec_aed.f90`, `msspec.aed`).
- Bumped C ABI to `v8` with `msspec_xas_point`, `msspec_leed_scan`, and `msspec_aed_scan`.
- Added physics-invariant test suite `tests/test_spectroscopies.py` (`XAS` atomic limit & isotropic average, `LEED` partial-wave sum & time-reversal reciprocity, `AED` isotropy & `C4` symmetry).
- Verified all 35 tests pass under `-DMSSPEC_DEBUG_CHECKS=ON` (`-fcheck=all -ffpe-trap=invalid,zero,overflow`).

## v0.0.8
- Added matrix-free Rehr–Albers (1990) separable propagator (`spec_rehr_albers.f90`) with factored Wigner-`d` bond-frame rotations and thread-private scratch buffers (`ABI v7`).
- Completed large-cluster scaling study (`evals/bench_scaling.py`, `v0.0.8_scaling_study.png`): `N = 50, lmax = 25` (`17.4 GB` dense `TG`) in `28.3 s` and `N = 181, lmax = 11` (`10.4 GB` dense `TG`) in `27.1 s` with flat RSS.

## v0.0.7
- Added scalar-relativistic `phagen` scattering (`tl-sr` `L2 = 7.39e-7` on `MgO`) and dynamic per-type `lmax_mode` (`ABI v6`).
- Extended `E2` to run all 20 materials end-to-end through pure Fortran 2008+ `phagen → libspec → PEDResult`.
- Added `scan_theta`, `scan_phi`, `scan_energy` (`EnergyScanResult`), `scan_stereogram`, `run_ped_multi_emitter`, `PEDResult.broaden`, and Delaunay `add_empty_spheres`.

## v0.0.6
- Replaced all legacy Fortran 77 `phagen` code (deleted 23,083 lines) with pure Fortran 2008+ in-memory modules (`phagen_{occ_data,atomic,muffin_tin,xc,scatter_f90,driver}.f90`).
- Added automated zero-F77 enforcement to `E6`.

## v0.0.5
- Added `docs/tutorial.md`, `evals/plot_parity.py`, `OMP_NUM_THREADS=1` determinism gate, and full `E0–E6` verification.

## v0.0.4
- Integrated pure F2008+ uniform-mesh Numerov radial solver, `E2` gate, and `run_ped_from_atoms`.

## v0.0.3
- Added unified `SE`/`RE` (all 6 renormalization modes `0..5`), general recursive Möbius `CE`, OpenMP propagator, `run_sweep`, and `E5`.

## v0.0.2
- Added clean-room F2008+ `libmsspec_spec.so` (`MI`, `SM`, `PED`, `EIG`), HDF5/stereographic `PEDResult`, and 20-material `E3`/`E4` parity.

## v0.0.1
- Initial foundation: `spec_math.f90` (`lmax ≤ 60`), `cffi` ABI, frozen config dataclasses, `Cluster` (zero ASE monkey-patching), `seteqs_cluster`, `rfactor`, and `E0`/`E1`/`E6`.
