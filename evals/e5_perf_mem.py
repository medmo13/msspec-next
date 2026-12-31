"""E5: Performance, static BSS, peak RSS, and 100-iteration leak evaluations."""

from __future__ import annotations

import resource
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from ase import Atoms

from msspec._capi import find_library_path
from msspec.cluster import Cluster
from msspec.config import (
    DetectorConfig,
    MSAlgorithm,
    MuffinTinConfig,
    ParityMode,
    PEDConfig,
    SolverConfig,
    SourceConfig,
)
from msspec.ped import run_ped
from msspec.phagen_bridge import (
    RadialData,
    TMatrixData,
    load_cluster_clu,
    load_tmatrix_rad,
    load_tmatrix_tl,
)

ORACLE_ROOT = Path(__file__).resolve().parents[2] / "rebuild_MI" / "old_lmax11"


def _rss_mb() -> float:
    """Return current resident set size (VmRSS on Linux, ru_maxrss fallback elsewhere)."""
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return float(parts[1]) / 1024.0
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _bench_material(mat: str) -> dict[str, object]:
    base = ORACLE_ROOT / mat
    clu, atypes = load_cluster_clu(base / "calc/output/cluster.clu", absorber_idx=0, uj2=0.0)
    tmat = load_tmatrix_tl(base / "calc/output/tmatrix.tl")
    rad = load_tmatrix_rad(base / "calc/output/tmatrix.rad")
    z_surf = float(np.max(clu.atoms.positions[:, 2]))
    th = np.linspace(-70.0, 70.0, 141)
    ph = np.zeros_like(th)
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=1199.32 if mat == "MgO" else 1176.15,
        muffin_tin=MuffinTinConfig(interstitial_potential_ev=0.0),
        source=SourceConfig(photon_energy_ev=1253.6, theta_deg=-55.0, phi_deg=0.0),
        detector=DetectorConfig(rotate_sample=True),
        solver=SolverConfig(algorithm=MSAlgorithm.MI, parity_mode=ParityMode.CODATA),
    )
    t0 = time.perf_counter()
    _ = run_ped(clu, atypes, tmat, rad, cfg, th, ph, initl=2, ipotc=1, z_surf=z_surf)
    dt = time.perf_counter() - t0
    return {"material": mat, "n_atoms": len(clu), "lmax": tmat.lmax_global, "elapsed_s": float(dt)}


def run_e5() -> dict[str, object]:
    """Run static BSS, peak RSS, MgO/AlN wall-time, and 100x in-process leak check."""
    lib_path = find_library_path()
    bss_bytes = -1
    if lib_path.exists() and shutil.which("size"):
        lines = subprocess.check_output(["size", str(lib_path)], text=True).strip().splitlines()
        if len(lines) >= 2:
            bss_bytes = int(lines[1].split()[2])
    bss_ok = 0 <= bss_bytes < 10 * 1024 * 1024

    benches = [_bench_material(m) for m in ("MgO", "AlN") if (ORACLE_ROOT / m).exists()]

    # 100-iteration in-process leak check on 5-atom cluster
    atoms = Atoms(
        symbols=["Cu"] * 5,
        positions=[
            [0.0, 0.0, 0.0],
            [2.1, 0.0, 1.8],
            [-2.1, 0.0, 1.8],
            [0.0, 2.1, 1.8],
            [0.0, -2.1, 1.8],
        ],
    )
    clu = Cluster(atoms=atoms, absorber=0, mean_square_vibration=np.zeros(5))
    atypes = np.ones(5, dtype=np.int32)
    tmat = TMatrixData(
        k_wave=10.0 + 0.05j,
        lmax_type=np.array([3], dtype=np.int32),
        tl=np.asfortranarray(
            np.array([[0.25 - 0.1j], [0.15 - 0.15j], [0.08 - 0.08j], [0.03 - 0.03j]])
        ),
        n_types=1,
        lmax_global=3,
    )
    rad = RadialData(regular=np.array([0.02 + 0.001j, 0.05 - 0.002j, 0.0j, 0.0j, 0.0j]))
    cfg = PEDConfig(
        level="2p",
        kinetic_energy_ev=400.0,
        solver=SolverConfig(algorithm=MSAlgorithm.MI, parity_mode=ParityMode.CODATA),
    )
    th = np.linspace(-40.0, 40.0, 9)
    ph = np.zeros_like(th)

    # Warm up once
    _ = run_ped(clu, atypes, tmat, rad, cfg, th, ph, z_surf=1.8)
    rss_before = _rss_mb()
    for _ in range(100):
        _ = run_ped(clu, atypes, tmat, rad, cfg, th, ph, z_surf=1.8)
    rss_after = _rss_mb()
    rss_growth_mb = rss_after - rss_before
    leak_ok = rss_growth_mb < 20.0

    return {
        "tier": "E5",
        "name": "perf_and_memory",
        "passed": bss_ok and leak_ok,
        "static_bss_bytes": bss_bytes,
        "peak_rss_mb": _peak_rss_mb(),
        "vm_rss_before_mb": float(rss_before),
        "vm_rss_after_mb": float(rss_after),
        "rss_growth_100x_mb": float(rss_growth_mb),
        "leak_ok": leak_ok,
        "benchmarks": benches,
    }
