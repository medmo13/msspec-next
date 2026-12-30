"""Reproducible large-cluster scaling and Rehr-Albers accuracy benchmark (v0.0.8)."""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.build import bulk

from msspec.cluster import Cluster, hemispherical_cluster
from msspec.config import (
    DetectorConfig,
    MSAlgorithm,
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
from msspec.rfactor import l2_rel_err, pearson_r

ORACLE_MGO = Path(__file__).resolve().parents[2] / "rebuild_MI" / "old_lmax11" / "MgO"
REPORT_DIR = Path(__file__).resolve().parent / "reports"


def _synthetic_tmat(lmax: int) -> tuple[TMatrixData, RadialData]:
    ls = np.arange(lmax + 1, dtype=np.float64)
    tl_col = 0.25 * np.exp(-0.16 * ls) * (1.0 - 0.5j)
    tmat = TMatrixData(
        k_wave=17.76 + 0.05j,
        lmax_type=np.array([lmax], dtype=np.int32),
        tl=np.asfortranarray(tl_col[:, None], dtype=np.complex128),
        n_types=1,
        lmax_global=lmax,
    )
    rad = RadialData(regular=np.array([0.0046 + 0.0004j, 0.0043 - 0.00001j, 0j, 0j, 0j]))
    return tmat, rad


def _mgo_cluster_approx_n(target_n: int) -> Cluster:
    mgo = bulk("MgO", "rocksalt", a=4.212, cubic=True)
    # Tune hemisphere radius to land closely on target_n atoms
    radius_map = {14: 3.1, 23: 4.3, 50: 5.5, 100: 7.0, 200: 8.9}
    rad = radius_map.get(target_n, 5.5)
    clu = hemispherical_cluster(mgo, planes=8, radius=rad, emitter_symbol="Mg", emitter_plane=0)
    # Trim farthest atoms symmetrically if slightly above target_n
    if len(clu) > target_n:
        pos = clu.atoms.positions
        d = np.linalg.norm(pos - pos[clu.absorber], axis=1)
        keep = np.argsort(d)[:target_n]
        abs_new = int(np.flatnonzero(keep == clu.absorber)[0])
        clu = Cluster(
            atoms=clu.atoms[keep], absorber=abs_new, mean_square_vibration=np.zeros(len(keep))
        )
    else:
        clu = Cluster(
            atoms=clu.atoms.copy(),
            absorber=clu.absorber,
            mean_square_vibration=np.zeros(len(clu)),
        )
    return clu


def _make_cfg(
    algo: MSAlgorithm,
    *,
    n_scat: int = 4,
    ra: int = 0,
    renorm_mode: int = 0,
    ce_group_size: int = 5,
    ke: float = 1199.32,
) -> PEDConfig:
    return PEDConfig(
        level="2p",
        kinetic_energy_ev=ke,
        source=SourceConfig(photon_energy_ev=1253.6, theta_deg=-55.0, phi_deg=0.0),
        detector=DetectorConfig(rotate_sample=True),
        solver=SolverConfig(
            algorithm=algo,
            scattering_order=n_scat,
            ra_cutoff=ra,
            renorm_mode=renorm_mode,
            renorm_order=1,
            ce_group_size=ce_group_size,
            parity_mode=ParityMode.LEGACY_COMPAT,
        ),
    )


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def run_study() -> dict[str, object]:
    th_bench = np.linspace(-70.0, 70.0, 36)
    ph_bench = np.zeros_like(th_bench)

    # 1) Scaling vs N at lmax=11
    n_sweep: list[dict[str, object]] = []
    tmat11, rad11 = _synthetic_tmat(11)
    for target_n in (14, 23, 50, 100, 200):
        clu = _mgo_cluster_approx_n(target_n)
        n_act = len(clu)
        atypes = np.ones(n_act, dtype=np.int32)
        z_surf = float(np.max(clu.atoms.positions[:, 2]))
        dense_mb = ((n_act * 144) ** 2 * 16) / (1024.0**2)
        row: dict[str, object] = {"n_atoms": n_act, "dense_tg_mb": round(dense_mb, 1)}

        # Dense MI / SE / RE / CE where dense TG < 1.2 GB (N <= 50)
        if n_act <= 50:
            dense_algos: list[tuple[str, MSAlgorithm, dict[str, int]]] = [
                ("MI", MSAlgorithm.MI, {}),
                ("SE", MSAlgorithm.SE, {"n_scat": 4}),
                ("RE", MSAlgorithm.RE, {"n_scat": 4, "renorm_mode": 1}),
            ]
            if n_act <= 14:
                dense_algos.append(("CE", MSAlgorithm.CE, {"ce_group_size": 5}))
            for label, algo, kw in dense_algos:
                t0 = time.perf_counter()
                run_ped(
                    clu,
                    atypes,
                    tmat11,
                    rad11,
                    _make_cfg(algo, **kw),
                    th_bench,
                    ph_bench,
                    z_surf=z_surf,
                )
                row[f"{label}_s"] = round(time.perf_counter() - t0, 4)

        # Matrix-free Rehr-Albers SE(n_scat=4) for ALL N up to 200
        for ra in (1, 2, 3):
            if n_act == 200 and ra == 3:
                continue
            t0 = time.perf_counter()
            run_ped(
                clu,
                atypes,
                tmat11,
                rad11,
                _make_cfg(MSAlgorithm.SE, n_scat=4, ra=ra),
                th_bench,
                ph_bench,
                z_surf=z_surf,
            )
            row[f"RA{ra}_s"] = round(time.perf_counter() - t0, 4)

        row["rss_mb"] = round(_peak_rss_mb(), 1)
        n_sweep.append(row)
        print(f"[N={n_act:3d}] {row}", flush=True)

    # 2) Scaling vs lmax at N=50
    lmax_sweep: list[dict[str, object]] = []
    clu50 = _mgo_cluster_approx_n(50)
    at50 = np.ones(len(clu50), dtype=np.int32)
    z50 = float(np.max(clu50.atoms.positions[:, 2]))
    for lmax in (11, 15, 20, 25):
        tmat_l, rad_l = _synthetic_tmat(lmax)
        nlm = (lmax + 1) ** 2
        dense_mb = ((len(clu50) * nlm) ** 2 * 16) / (1024.0**2)
        row_l: dict[str, object] = {"lmax": lmax, "nlm": nlm, "dense_tg_mb": round(dense_mb, 1)}
        if lmax <= 11:
            t0 = time.perf_counter()
            run_ped(
                clu50,
                at50,
                tmat_l,
                rad_l,
                _make_cfg(MSAlgorithm.MI),
                th_bench,
                ph_bench,
                z_surf=z50,
            )
            row_l["MI_s"] = round(time.perf_counter() - t0, 4)
        for ra in (1, 2):
            t0 = time.perf_counter()
            run_ped(
                clu50,
                at50,
                tmat_l,
                rad_l,
                _make_cfg(MSAlgorithm.SE, n_scat=4, ra=ra),
                th_bench,
                ph_bench,
                z_surf=z50,
            )
            row_l[f"RA{ra}_s"] = round(time.perf_counter() - t0, 4)
        lmax_sweep.append(row_l)
        print(f"[lmax={lmax:2d}] {row_l}", flush=True)

    # 3) Real MgO 23-atom accuracy vs exact MI
    clu_mgo, at_mgo = load_cluster_clu(
        ORACLE_MGO / "calc/output/cluster.clu", absorber_idx=0, uj2=0.0
    )
    tmat_mgo = load_tmatrix_tl(ORACLE_MGO / "calc/output/tmatrix.tl")
    rad_mgo = load_tmatrix_rad(ORACLE_MGO / "calc/output/tmatrix.rad")
    old = np.asarray(
        [
            [float(x) for x in ln.split()[1:6]]
            for ln in (ORACLE_MGO / "calc/output/results.dat").read_text().splitlines()
            if len(ln.split()) == 6 and ln.split()[0] == "3"
        ],
        dtype=np.float64,
    )
    th, ph, ke = old[:, 0], old[:, 1], float(old[0, 2])
    z_mgo = float(np.max(clu_mgo.atoms.positions[:, 2]))
    res_mi = run_ped(
        clu_mgo, at_mgo, tmat_mgo, rad_mgo, _make_cfg(MSAlgorithm.MI, ke=ke), th, ph, z_surf=z_mgo
    )
    ra_acc: list[dict[str, object]] = []
    curves: dict[str, list[float]] = {"MI": res_mi.cross_section.tolist()}
    for ra in (1, 2, 3, 4, 6, 8):
        t0 = time.perf_counter()
        res_ra = run_ped(
            clu_mgo,
            at_mgo,
            tmat_mgo,
            rad_mgo,
            _make_cfg(MSAlgorithm.SE, n_scat=25, ra=ra, ke=ke),
            th,
            ph,
            z_surf=z_mgo,
        )
        dt = time.perf_counter() - t0
        err = l2_rel_err(res_mi.cross_section, res_ra.cross_section)
        corr = pearson_r(res_mi.cross_section, res_ra.cross_section)
        ra_acc.append({"n_ra": ra, "l2_rel": err, "pearson_r": corr, "time_s": round(dt, 4)})
        if ra in (1, 2, 4):
            curves[f"RA{ra}"] = res_ra.cross_section.tolist()
        print(f"[RA acc n_ra={ra}] L2={err:.3e}, r={corr:.9f}, t={dt:.3f}s", flush=True)

    payload: dict[str, object] = {
        "version": "0.0.8",
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "n_sweep_lmax11": n_sweep,
        "lmax_sweep_n50": lmax_sweep,
        "mgo_ra_accuracy": ra_acc,
        "theta_deg": th.tolist(),
        "mgo_curves": curves,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORT_DIR / "v0.0.8_scaling.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _plot_study(payload, REPORT_DIR / "v0.0.8_scaling_study.png")
    return payload


def _plot_study(payload: dict[str, object], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2))

    # (a) Wall time vs N (log-log)
    ax = axes[0, 0]
    n_rows = payload["n_sweep_lmax11"]
    assert isinstance(n_rows, list)
    for key, label, color, marker, ls in (
        ("MI_s", "Matrix inversion (LU)", "#1a237e", "o", "-"),
        ("SE_s", "Dense SE (n=4)", "#5c6bc0", "s", "--"),
        ("RE_s", "Dense RE (n=4)", "#8e24aa", "^", ":"),
        ("CE_s", "Cluster expansion (CE)", "#00897b", "D", "-."),
        ("RA1_s", "Matrix-free SE + RA(1)", "#e65100", "o", "-"),
        ("RA2_s", "Matrix-free SE + RA(2)", "#fb8c00", "s", "--"),
        ("RA3_s", "Matrix-free SE + RA(3)", "#c62828", "^", ":"),
    ):
        xs = [r["n_atoms"] for r in n_rows if key in r]
        ys = [r[key] for r in n_rows if key in r]
        if xs:
            ax.loglog(xs, ys, label=label, color=color, marker=marker, ls=ls, lw=1.6, ms=5.5)
    ax.set_xlabel("Cluster size N (atoms)")
    ax.set_ylabel("Wall time (s)")
    ax.set_title("(a) Scaling with cluster size (lmax = 11)")
    ax.grid(True, which="both", alpha=0.25, lw=0.6)
    ax.legend(fontsize=7.1, frameon=True, framealpha=0.93, loc="lower right")

    # (b) Wall time vs lmax at N=50
    ax = axes[0, 1]
    l_rows = payload["lmax_sweep_n50"]
    assert isinstance(l_rows, list)
    ls_x = [r["lmax"] for r in l_rows]
    for key, label, color, marker in (
        ("MI_s", "Matrix inversion (LU)", "#1a237e", "o"),
        ("RA1_s", "Matrix-free SE + RA(1)", "#e65100", "s"),
        ("RA2_s", "Matrix-free SE + RA(2)", "#c62828", "^"),
    ):
        xs = [r["lmax"] for r in l_rows if key in r]
        ys = [r[key] for r in l_rows if key in r]
        if xs:
            ax.semilogy(xs, ys, label=label, color=color, marker=marker, lw=1.7, ms=6.0)
    ax.set_xticks(ls_x)
    ax.set_xlabel("Angular momentum cutoff lmax")
    ax.set_ylabel("Wall time (s)")
    ax.set_title("(b) Scaling with lmax (N = 50 atoms)")
    ax.grid(True, which="both", alpha=0.25, lw=0.6)
    ax.legend(fontsize=8.0, frameon=True, framealpha=0.92)

    # (c) Rehr-Albers error vs n_ra on MgO
    ax = axes[1, 0]
    acc = payload["mgo_ra_accuracy"]
    assert isinstance(acc, list)
    n_ra = [r["n_ra"] for r in acc]
    l2s = [r["l2_rel"] for r in acc]
    ax.semilogy(n_ra, l2s, "o-", color="#c62828", lw=1.8, ms=6.5, label="Relative L2 vs MI")
    ax.set_xticks(n_ra)
    ax.set_xlabel("Rehr-Albers order n_RA")
    ax.set_ylabel("Relative L2 error vs MI")
    ax.set_title("(c) Rehr-Albers convergence (MgO, 23 atoms, lmax = 11)")
    ax.grid(True, which="both", alpha=0.25, lw=0.6)
    for x_v, y_v in zip(n_ra, l2s, strict=True):
        ax.annotate(
            f"{y_v:.1e}",
            (x_v, y_v),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=7.2,
        )
    ax.set_ylim(min(l2s) * 0.35, max(l2s) * 4.5)
    ax.legend(fontsize=8.0, frameon=True, framealpha=0.92)

    # (d) Polar curve overlay MgO MI vs RA(1,2,4)
    ax = axes[1, 1]
    th = payload["theta_deg"]
    curves = payload["mgo_curves"]
    assert isinstance(th, list) and isinstance(curves, dict)
    ax.plot(th, curves["MI"], color="#1a237e", lw=1.8, label="Matrix inversion (LU)")
    ax.plot(th, curves["RA1"], color="#fb8c00", lw=1.1, ls=":", label="SE + RA(1)")
    ax.plot(th, curves["RA2"], color="#e65100", lw=1.2, ls="--", label="SE + RA(2)")
    ax.plot(th, curves["RA4"], color="#00897b", lw=1.2, ls="-.", label="SE + RA(4)")
    ax.set_xlabel("Polar angle θ (°)")
    ax.set_ylabel("Cross section (a.u.)")
    ax.set_title("(d) MgO 2p (1199.3 eV): MI vs Rehr-Albers")
    y_max = max(float(np.max(curves["MI"])), float(np.max(curves["RA1"])))
    ax.set_ylim(0.0, y_max * 1.18)
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.legend(fontsize=7.8, frameon=True, framealpha=0.93, ncol=2, loc="upper center")

    fig.tight_layout(h_pad=2.6, w_pad=2.4)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    run_study()
