# Changelog

All versions remain in `0.0.x` until explicitly approved for `0.1.0`.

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
