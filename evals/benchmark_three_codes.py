"""Three-code benchmark: Legacy MsSpec (F77) vs Fresh Local EDAC (C++) vs msspec-next v0.0.42.

Compares accuracy (Pearson r, Pendry R_P, mean-normalized relative L2), wall-clock
time, and peak RSS memory across matched Ag(001) 3d, Cu(001) 2p3/2, and MgO(001) Mg 2p
polar diffraction scans (plus large-cluster Au(001) 4f N=200 Dirac RA scaling).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import msspec  # noqa: E402
from msspec.phagen_bridge import load_cluster_clu  # noqa: E402
from msspec.rfactor import l2_rel_err, pearson_r, r_pendry  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
ORACLE_ROOT = WORKSPACE_ROOT / "rebuild_MI" / "old_lmax11"
LEGACY_REF_DIR = WORKSPACE_ROOT / "Tests4MsSpec" / "data"
LEGACY_PY = WORKSPACE_ROOT / "build_msspec" / "msspec_python3" / "_venv" / "bin" / "python"
EDAC_BIN = Path("/tmp/edac_bench/edac")

MATERIALS = [
    {
        "name": "Ag(001) 3d",
        "key": "Ag",
        "level": "3d",
        "edac_level": "3d",
        "ke_ev": 875.1,
        "photon_ev": 1253.6,
        "lmax": 11,
        "v0_ev": 10.5,
        "imfp_ang": 13.0,
    },
    {
        "name": "Cu(001) 2p3/2",
        "key": "Cu",
        "level": "2p3/2",
        "edac_level": "2p",
        "ke_ev": 316.4,
        "photon_ev": 1253.6,
        "lmax": 11,
        "v0_ev": 10.0,
        "imfp_ang": 8.0,
    },
    {
        "name": "MgO(001) Mg 2p",
        "key": "MgO",
        "level": "2p",
        "edac_level": "2p",
        "ke_ev": 1199.32,
        "photon_ev": 1253.6,
        "lmax": 11,
        "v0_ev": 10.0,
        "imfp_ang": 20.0,
    },
]


def _parse_time_rss(stderr: str) -> float:
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr)
    return float(m.group(1)) / 1024.0 if m else 0.0


def _run_edac(mat: dict[str, Any], clu_path: Path, workdir: Path) -> dict[str, Any]:
    clu, _ = load_cluster_clu(clu_path)
    pos = clu.atoms.get_positions()
    syms = clu.atoms.get_chemical_symbols()
    z_top = float(np.max(pos[:, 2]))
    total_t = 0.0
    max_rss = 0.0
    intens_sum: np.ndarray | None = None
    theta_arr: np.ndarray | None = None
    for pol in ("LPx", "LPy"):
        lines = [
            "verbose off",
            "cluster surface off",
            "cluster reference-point l(A) 0 0 0",
            "cluster Rmax l(A) 20.0",
        ]
        for s, (x, y, z) in zip(syms, pos, strict=True):
            lines.append(f"add cluster atom {s} l(A) {x:.4f} {y:.4f} {z:.4f}")
        lines += [
            "cluster Rmax l(A) 20.0",
            f"cluster natoms {len(clu)}",
            "emitters 1 l(A)",
            f"  {pos[clu.absorber, 0]:.4f} {pos[clu.absorber, 1]:.4f} {pos[clu.absorber, 2]:.4f} 0",
            f"initial state {mat['edac_level']}",
            f"polarization {pol}",
            "movable cluster",
            "beta 55",
            f"emission energy E(eV) {mat['ke_ev']:.2f} {mat['ke_ev']:.2f} 1",
            "emission angle theta 0 70 71",
            "emission angle phi 0 0 1",
            f"V0 E(eV) {mat['v0_ev']:.2f}",
            f"cluster surface l(A) {z_top:.4f}",
            f"imfp inline 1 l(A) {mat['imfp_ang']:.2f}",
            f"lmax {mat['lmax']}",
            "iteration recursion",
            "orders 1 4",
            "muffin-tin",
            "temperature 293 420",
            "emission angle window 0",
            f"scan pd edac_{pol}.dat",
            "end",
        ]
        inp_file = workdir / f"{mat['key']}_{pol}.ms"
        inp_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        t0 = time.perf_counter()
        proc = subprocess.run(
            ["/usr/bin/time", "-v", str(EDAC_BIN)],
            stdin=inp_file.open("r", encoding="utf-8"),
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"EDAC failed ({pol}, {mat['key']}):\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}"
            )
        total_t += time.perf_counter() - t0
        max_rss = max(max_rss, _parse_time_rss(proc.stderr))
        out_file = workdir / f"edac_{pol}.dat"
        rows = []
        for line in out_file.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) in (2, 3):
                try:
                    rows.append((float(parts[0]), float(parts[-1])))
                except ValueError:
                    continue
        arr = np.asarray(rows, dtype=np.float64)
        theta_arr = arr[:, 0]
        intens_sum = arr[:, 1] if intens_sum is None else intens_sum + arr[:, 1]
    assert theta_arr is not None and intens_sum is not None
    return {"theta": theta_arr, "intensity": 0.5 * intens_sum, "time_s": total_t, "rss_mb": max_rss}


def _run_msspec_next_sub(
    mat: dict[str, Any], clu_path: Path, algo: str, n_threads: int
) -> dict[str, Any]:
    script = f"""
import pathlib, resource, time, numpy as np
from msspec import (
    MSAlgorithm,
    PEDConfig,
    SolverConfig,
    SourceConfig,
    TMatrixConfig,
    run_ped_from_atoms,
)
from msspec.phagen_bridge import load_cluster_clu
clu, _ = load_cluster_clu({str(clu_path)!r})
cfg = PEDConfig(
    level={mat["level"]!r},
    kinetic_energy_ev={mat["ke_ev"]!r},
    source=SourceConfig(photon_energy_ev={mat["photon_ev"]!r}),
    tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt={mat["lmax"]!r}),
    solver=SolverConfig(algorithm=MSAlgorithm({algo!r}), num_threads={n_threads!r}),
)
th = np.linspace(0.0, 70.0, 71)
ph = np.zeros_like(th)
t0 = time.perf_counter()
res = run_ped_from_atoms(clu, cfg, th, ph)
dt = time.perf_counter() - t0
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
vm = pathlib.Path("/proc/self/status")
if vm.exists():
    for line in vm.read_text().splitlines():
        if line.startswith("VmHWM:"):
            rss = float(line.split()[1]) / 1024.0
import json
print(json.dumps({{
    "theta": th.tolist(),
    "intensity": res.cross_section.tolist(),
    "time_s": dt,
    "rss_mb": rss,
}}))
"""
    env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": str(n_threads), "PATH": "/usr/bin:/bin"}
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _run_legacy_msspec_sub(mat: dict[str, Any], clu_path: Path) -> dict[str, Any] | None:
    """Run legacy F77 MsSpec inside its isolated Python 3.11 venv if available."""
    if not LEGACY_PY.exists():
        return None
    clu_ref, _ = load_cluster_clu(clu_path)
    pos_list = clu_ref.atoms.get_positions().tolist()
    syms_list = clu_ref.atoms.get_chemical_symbols()
    abs_idx = int(clu_ref.absorber)
    legacy_src = str(WORKSPACE_ROOT / "build_msspec" / "msspec_python3" / "src")
    with tempfile.TemporaryDirectory(prefix=f"old_msspec_{mat['key']}_") as td:
        calc_dir = str(Path(td) / "calc")
        script = f"""
import json, pathlib, resource, time, numpy as np
from ase import Atoms
from msspec.calculator import MSSPEC
clu = Atoms(symbols={syms_list!r}, positions={pos_list!r})
clu.absorber = {abs_idx}
calc = MSSPEC(spectroscopy='PED', algorithm='inversion', folder={calc_dir!r})
calc.set_atoms(clu)
calc.tmatrix_parameters.lmax_mode = 'imposed'
calc.tmatrix_parameters.lmaxt = {mat["lmax"]}
t0 = time.perf_counter()
data = calc.get_theta_scan(level={mat["level"]!r}, theta=np.linspace(0.0, 70.0, 71), phi=0.0)
dt = time.perf_counter() - t0
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
vm = pathlib.Path("/proc/self/status")
if vm.exists():
    for line in vm.read_text().splitlines():
        if line.startswith("VmHWM:"):
            rss = float(line.split()[1]) / 1024.0
dset = data[0]
th = np.asarray(dset.theta, dtype=float).tolist()
cs = np.asarray(dset.cross_section, dtype=float).tolist()
print(json.dumps({{
    "theta": th,
    "intensity": cs,
    "time_s": dt,
    "rss_mb": rss,
    "n_atoms": len(clu),
}}))
"""
        env = {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": legacy_src,
        }
        try:
            proc = subprocess.run(
                [str(LEGACY_PY), "-c", script],
                capture_output=True,
                text=True,
                env=env,
                timeout=120,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return json.loads(proc.stdout.strip().splitlines()[-1])
            print(f"[legacy MsSpec stderr {mat['key']}]: {proc.stderr[-400:]}")
        except Exception as exc:
            print(f"[legacy MsSpec error {mat['key']}]: {exc}")
        return None


def _run_au200_scaling() -> dict[str, Any]:
    script = """
import json, pathlib, resource, time, numpy as np
from ase import Atoms
from msspec import (
    Cluster,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    SolverConfig,
    TMatrixConfig,
    run_ped_dirac,
)
from msspec.phagen_bridge import DiracTMatrixData
coords = [
    [ix*2.88-5.76, iy*2.88-5.76, -iz*2.04]
    for iz in range(8) for ix in range(5) for iy in range(5)
]
clu = Cluster(atoms=Atoms("Au200", positions=np.array(coords[:200])), absorber=12)
atypes = np.ones(200, dtype=np.int32)
lmax = 8; nk = 2*lmax+1
tl = np.zeros((nk, 1), dtype=np.complex128, order="F")
for ik in range(nk):
    lv = (ik + 1) // 2
    tl[ik, 0] = (0.04 / (1.0 + 0.5*lv*lv)) * (0.5 + 0.86j)
dtmat = DiracTMatrixData(
    k_wave=8.0+0.55j,
    lmax_type=np.array([lmax], dtype=np.int32),
    tl_kappa=tl,
    n_types=1,
    lmax_global=lmax,
    rad_minus=1.0+0j,
    rad_plus=1.0+0j,
)
cfg = PEDConfig(
    level="4f7/2",
    kinetic_energy_ev=250.0,
    muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
    tmatrix=TMatrixConfig(lmaxt=lmax, lmax_mode="imposed"),
    solver=SolverConfig(
        algorithm=MSAlgorithm.GMRES,
        ra_cutoff=3,
        gmres_restart=4,
        gmres_tol=1e-4,
        num_threads=4,
    ),
)
t0 = time.perf_counter()
res = run_ped_dirac(clu, atypes, dtmat, cfg, np.array([0.0]), np.array([0.0]), z_surf=0.0)
dt = time.perf_counter() - t0
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
vm = pathlib.Path("/proc/self/status")
if vm.exists():
    for line in vm.read_text().splitlines():
        if line.startswith("VmHWM:"):
            rss = float(line.split()[1]) / 1024.0
print(json.dumps({"time_s": dt, "rss_mb": rss, "cross0": float(res.cross_section[0])}))
"""
    env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "4", "PATH": "/usr/bin:/bin"}
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _norm(y: np.ndarray) -> np.ndarray:
    m = float(np.mean(y))
    return y / m if m > 0 else y


def main() -> int:
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="edac_3code_") as td:
        td_path = Path(td)
        for mat in MATERIALS:
            clu_path = ORACLE_ROOT / mat["key"] / "calc" / "output" / "cluster.clu"
            ref_path = LEGACY_REF_DIR / f"{mat['key']}_theta_scan.txt"
            raw = np.loadtxt(ref_path)
            mask = (raw[:, 0] >= -1e-6) & (raw[:, 0] <= 70.0 + 1e-6) & (np.abs(raw[:, 1]) < 1e-6)
            ref_th = raw[mask, 0]
            ref_y = raw[mask, 3]

            edac_r = _run_edac(mat, clu_path, td_path / mat["key"] if False else td_path)
            next_1t = _run_msspec_next_sub(mat, clu_path, "MI", 1)
            next_4t = _run_msspec_next_sub(mat, clu_path, "MI", 4)
            next_gm = _run_msspec_next_sub(mat, clu_path, "GMRES", 1)
            old_run = _run_legacy_msspec_sub(mat, clu_path)

            th = np.asarray(next_1t["theta"], dtype=np.float64)
            y_next = np.asarray(next_1t["intensity"], dtype=np.float64)
            if old_run is not None and "intensity" in old_run:
                y_old = np.interp(th, old_run["theta"], old_run["intensity"])
            else:
                y_old = np.interp(th, ref_th, ref_y)
            y_edac = np.interp(th, edac_r["theta"], edac_r["intensity"])

            entry = {
                "material": mat["name"],
                "key": mat["key"],
                "n_atoms": len(load_cluster_clu(clu_path)[0]),
                "ke_ev": mat["ke_ev"],
                "lmax": mat["lmax"],
                "theta": th.tolist(),
                "y_old_norm": _norm(y_old).tolist(),
                "y_edac_norm": _norm(y_edac).tolist(),
                "y_next_norm": _norm(y_next).tolist(),
                "next_vs_old_r": float(pearson_r(y_old, y_next)),
                "next_vs_old_rp": float(r_pendry(th, _norm(y_old), _norm(y_next), v0i=4.0)),
                "next_vs_old_l2": float(l2_rel_err(_norm(y_old), _norm(y_next))),
                "next_vs_edac_r": float(pearson_r(y_edac, y_next)),
                "next_vs_edac_rp": float(r_pendry(th, _norm(y_edac), _norm(y_next), v0i=4.0)),
                "old_time_s": old_run["time_s"] if old_run else None,
                "old_rss_mb": old_run["rss_mb"] if old_run else None,
                "edac_time_s": edac_r["time_s"],
                "edac_rss_mb": edac_r["rss_mb"],
                "next_mi_1t_time_s": next_1t["time_s"],
                "next_mi_1t_rss_mb": next_1t["rss_mb"],
                "next_mi_4t_time_s": next_4t["time_s"],
                "next_mi_4t_rss_mb": next_4t["rss_mb"],
                "next_gmres_1t_time_s": next_gm["time_s"],
                "next_gmres_1t_rss_mb": next_gm["rss_mb"],
            }
            results.append(entry)
            print(
                f"{mat['name']}: next↔old r={entry['next_vs_old_r']:.5f} "
                f"(RP={entry['next_vs_old_rp']:.4f}) "
                f"| next↔EDAC r={entry['next_vs_edac_r']:.4f} "
                f"| t(old)={entry['old_time_s']} t(EDAC)={entry['edac_time_s']:.2f}s "
                f"t(next-MI-1t)={entry['next_mi_1t_time_s']:.2f}s "
                f"t(next-MI-4t)={entry['next_mi_4t_time_s']:.2f}s"
            )

    au200 = _run_au200_scaling()
    print(
        f"Au(001) 4f N=200 lmax=8 Dirac RA GMRES (4t): "
        f"t={au200['time_s']:.2f}s RSS={au200['rss_mb']:.1f} MB"
    )

    report = {"version": msspec.__version__, "materials": results, "au200_dirac_ra_4t": au200}
    out_dir = REPO_ROOT / "evals" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"v{msspec.__version__}_three_codes_benchmark.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Publication-grade 2x3 figure
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6), constrained_layout=True)
    fig.suptitle(
        "Three-Code Benchmark: Legacy MsSpec (F77) vs Fresh Local EDAC (C++) "
        f"vs msspec-next v{msspec.__version__}",
        fontsize=13,
        fontweight="bold",
    )
    for col, entry in enumerate(results):
        ax = axes[0, col]
        th = np.asarray(entry["theta"])
        ax.plot(th, entry["y_old_norm"], "k-", lw=2.0, label="Legacy MsSpec (F77)")
        ax.plot(
            th, entry["y_edac_norm"], color="#d97706", ls="--", lw=1.6, label="Fresh EDAC (C++)"
        )
        ax.plot(
            th,
            entry["y_next_norm"],
            color="#0284c7",
            ls=":",
            lw=2.2,
            label=f"msspec-next v{msspec.__version__}",
        )
        ax.set_title(
            f"{entry['material']} (N={entry['n_atoms']}, lmax={entry['lmax']})\n"
            f"r(next,Old)={entry['next_vs_old_r']:.4f} | "
            f"r(next,EDAC)={entry['next_vs_edac_r']:.3f}",
            fontsize=9.5,
        )
        ax.set_xlabel("Polar angle θ (°)")
        ax.set_ylabel("Mean-normalized I(θ)")
        ax.grid(alpha=0.25)
        if col == 0:
            ax.legend(fontsize=8, frameon=True)

    names = [r["material"].split()[0] for r in results]
    x = np.arange(len(names))
    w = 0.2

    # Bottom-left: Wall time (s)
    ax_t = axes[1, 0]
    old_t = [r["old_time_s"] or 0.0 for r in results]
    ed_t = [r["edac_time_s"] for r in results]
    n1_t = [r["next_mi_1t_time_s"] for r in results]
    n4_t = [r["next_mi_4t_time_s"] for r in results]
    ax_t.bar(x - 1.5 * w, old_t, w, color="#374151", label="Legacy MsSpec (1t)")
    ax_t.bar(x - 0.5 * w, ed_t, w, color="#d97706", label="Fresh EDAC (1t)")
    ax_t.bar(x + 0.5 * w, n1_t, w, color="#0284c7", label="msspec-next MI (1t)")
    ax_t.bar(x + 1.5 * w, n4_t, w, color="#16a34a", label="msspec-next MI (4t)")
    ax_t.set_yscale("log")
    ax_t.set_xticks(x, names)
    ax_t.set_ylabel("Wall time (s, log scale)")
    ax_t.set_title("Solve + Potential Wall-Clock Time", fontsize=10)
    ax_t.grid(axis="y", alpha=0.25)
    ax_t.legend(fontsize=7.5)

    # Bottom-middle: Peak RSS (MB)
    ax_m = axes[1, 1]
    old_m = [r["old_rss_mb"] or 0.0 for r in results]
    ed_m = [r["edac_rss_mb"] for r in results]
    n1_m = [r["next_mi_1t_rss_mb"] for r in results]
    ng_m = [r["next_gmres_1t_rss_mb"] for r in results]
    ax_m.bar(x - 1.5 * w, old_m, w, color="#374151", label="Legacy MsSpec")
    ax_m.bar(x - 0.5 * w, ed_m, w, color="#d97706", label="Fresh EDAC")
    ax_m.bar(x + 0.5 * w, n1_m, w, color="#0284c7", label="msspec-next MI")
    ax_m.bar(x + 1.5 * w, ng_m, w, color="#7c3aed", label="msspec-next GMRES")
    ax_m.set_xticks(x, names)
    ax_m.set_ylabel("Peak RSS (MB)")
    ax_m.set_title("Process Peak RSS Memory", fontsize=10)
    ax_m.grid(axis="y", alpha=0.25)
    ax_m.legend(fontsize=7.5)

    # Bottom-right: Accuracy + Au200 scaling callout
    ax_a = axes[1, 2]
    r_old = [r["next_vs_old_r"] for r in results]
    r_ed = [r["next_vs_edac_r"] for r in results]
    ax_a.bar(x - 0.18, r_old, 0.34, color="#0284c7", label="Pearson r (next vs Old MsSpec)")
    ax_a.bar(x + 0.18, r_ed, 0.34, color="#d97706", label="Pearson r (next vs Fresh EDAC)")
    ax_a.axhline(0.95, color="#16a34a", ls=":", lw=1.2)
    ax_a.set_ylim(0.0, 1.08)
    ax_a.set_xticks(x, names)
    ax_a.set_ylabel("Pearson r")
    ax_a.set_title(
        f"Curve Agreement & Large-Cluster Scaling\n"
        f"Au200 4f (lmax=8, RA3, 4t): {au200['time_s']:.2f}s, {au200['rss_mb']:.1f} MB",
        fontsize=9.5,
    )
    ax_a.grid(axis="y", alpha=0.25)
    ax_a.legend(fontsize=7.5, loc="lower right")

    png_path = out_dir / f"v{msspec.__version__}_three_codes_benchmark.png"
    fig.savefig(png_path, dpi=180)
    plt.close(fig)
    print(f"Wrote {json_path} and {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
