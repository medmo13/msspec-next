"""Parallel parameter sweeps with automatic BLAS/OpenMP single-thread worker guards."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def _init_worker() -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


@dataclass(frozen=True, slots=True)
class Sweep:
    """Named parameter axis for reproducible sweep runs."""

    name: str
    values: tuple[object, ...]

    def __len__(self) -> int:
        return len(self.values)


def run_sweep(
    fn: Callable[[T], R],
    items: Sequence[T],
    *,
    max_workers: int | None = None,
) -> list[R]:
    """Evaluate ``fn(item)`` across ``items`` using isolated single-thread BLAS workers."""
    if len(items) == 0:
        return []
    if max_workers == 1 or len(items) == 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as pool:
        return list(pool.map(fn, items))
