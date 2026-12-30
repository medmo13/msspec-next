# Contributing to msspec-next

## Engineering Rules

1. **Zero Fortran 77:** Only modern free-form Fortran 2008+ (`.f90`) compiled under `-std=f2008 -Wall -Wextra -Werror -fimplicit-none -ffp-contract=off -fno-fast-math`. No `.f`/`.for`/`.f77`/`.inc` files, no `COMMON`, no `EQUIVALENCE`, no `STOP`, and no `-std=legacy` flags. Enforced automatically by `evals/e6_engineering.py`.
2. **Version Lock:** Keep versions in `0.0.x` until explicitly approved for `0.1.0`.
3. **Deterministic Threading:** Set `OPENBLAS_NUM_THREADS=1` when combining OpenBLAS/LAPACK with OpenMP to prevent thread-pool oversubscription.

## Local Development & Verification

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev,plot,docs]"
.venv/bin/ruff format --check src tests evals
.venv/bin/ruff check src tests evals
.venv/bin/pyright
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/pytest -v
.venv/bin/mkdocs build --strict
```

To verify runtime bounds and floating-point traps:

```bash
cmake -S . -B build_debug -G Ninja -DMSSPEC_DEBUG_CHECKS=ON
cmake --build build_debug
MSSPEC_LIB_PATH="$PWD/build_debug/libmsspec_spec.so" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/pytest -v
rm -rf build_debug
```
