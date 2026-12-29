"""Generate side-by-side atomic cluster + pure F2008+ end-to-end PED parity audit figure."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from evals.e2_phagen import _EDGE_TO_LEVEL, _load_input_ms_cluster, _read_spec_geometry
from evals.e4_materials import ORACLE_ROOT, _read_old_results
from msspec.config import (
    DetectorConfig,
    MSAlgorithm,
    MuffinTinConfig,
    ParityMode,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
    TMatrixConfig,
    VibrationalConfig,
)
from msspec.ped import run_ped_from_atoms
from msspec.rfactor import l2_rel_err, pearson_r

SENTINELS = ["MgO", "Cu", "Ag", "Al"]

ELEMENT_COLORS: dict[str, str] = {
    "Mg": "#2e7d32",
    "O": "#c62828",
    "Cu": "#d86b27",
    "Ag": "#78909c",
    "Al": "#455a64",
    "Bi": "#6a1b9a",
    "N": "#1565c0",
}
EMITTER_COLOR = "#d81b60"


def _plot_cluster_side(
    ax: plt.Axes, clu_pos: np.ndarray, symbols: list[str], absorber: int
) -> None:
    """Plot unclipped x-z side view of cluster with surface plane and emitter marker."""
    x = clu_pos[:, 0]
    z = clu_pos[:, 2]
    z_surf = float(np.max(z))
    z_min = float(np.min(z))
    x_abs, z_abs = float(x[absorber]), float(z[absorber])

    ax.axhline(z_surf, ls="--", lw=1.0, color="#37474f", zorder=1)
    ax.axhline(z_abs, ls=":", lw=0.8, color="#b0bec5", zorder=1)

    # Sort back-to-front by y so front atoms overlap naturally
    y = clu_pos[:, 1]
    order = np.argsort(y)
    for idx in order:
        if idx == absorber:
            continue
        sym = symbols[idx]
        col = ELEMENT_COLORS.get(sym, "#546e7a")
        ax.scatter(
            x[idx],
            z[idx],
            s=130,
            color=col,
            edgecolors="#263238",
            linewidths=0.75,
            alpha=0.92,
            zorder=3,
        )

    # Absorber / photoemitter on top
    ax.scatter(
        x_abs,
        z_abs,
        s=170,
        color=EMITTER_COLOR,
        edgecolors="#111111",
        linewidths=1.1,
        zorder=5,
    )

    handles: list[Line2D] = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=EMITTER_COLOR,
            markeredgecolor="#111111",
            markersize=7.5,
            label=f"{symbols[absorber]} (emitter)",
        )
    ]
    for sym in sorted(set(symbols)):
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=ELEMENT_COLORS.get(sym, "#546e7a"),
                markeredgecolor="#263238",
                markersize=6.5,
                label=sym,
            )
        )
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.26),
        ncol=len(handles),
        fontsize=7.3,
        frameon=True,
        framealpha=0.95,
        edgecolor="#cfd8dc",
        handletextpad=0.35,
        columnspacing=0.9,
        borderpad=0.3,
    )

    span_x = max(float(np.ptp(x)), 3.0)
    span_z = max(z_surf - z_min, 2.5)
    pad_x = max(1.0, 0.16 * span_x)
    pad_z_lo = max(0.8, 0.22 * span_z)
    pad_z_hi = max(0.8, 0.22 * span_z)
    ax.set_xlim(float(np.min(x)) - pad_x, float(np.max(x)) + pad_x)
    ax.set_ylim(z_min - pad_z_lo, z_surf + pad_z_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (Å)", fontsize=9)
    ax.set_ylabel("z (Å)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.22, lw=0.6)


def generate_parity_figure(output_path: Path) -> Path:
    """Render 2x4 side-by-side cluster + polar PED parity audit figure."""
    fig, axes = plt.subplots(2, 4, figsize=(15.4, 7.1))
    panel_labels_top = ["(a)", "(b)", "(c)", "(d)"]
    panel_labels_bot = ["(e)", "(f)", "(g)", "(h)"]
    shared_lines: list[Line2D] = []

    for col, mat in enumerate(SENTINELS):
        base = ORACLE_ROOT / mat
        txt_in = (base / "calc/input/input.ms").read_text(encoding="utf-8", errors="replace")
        m_edge = re.search(r"edge='([^']+)'", txt_in)
        edge = m_edge.group(1).strip().lower() if m_edge else "l2"
        level = _EDGE_TO_LEVEL[edge]
        th_lum, ph_lum, e_lum, vint = _read_spec_geometry(base / "calc/input/spec.dat")
        clu = _load_input_ms_cluster(base / "calc/input/input.ms")
        old = _read_old_results(base / "calc/output/results.dat")
        th, ph, ke = old[:, 0], old[:, 1], float(old[0, 2])
        old_cross = old[:, 4]

        cfg = PEDConfig(
            level=level,
            kinetic_energy_ev=ke,
            muffin_tin=MuffinTinConfig(interstitial_potential_ev=vint),
            tmatrix=TMatrixConfig(lmax_mode="imposed", lmaxt=11),
            source=SourceConfig(
                photon_energy_ev=e_lum,
                theta_deg=th_lum,
                phi_deg=ph_lum,
                polarization=Polarization.UNPOLARIZED,
            ),
            detector=DetectorConfig(rotate_sample=True),
            vibrations=VibrationalConfig(mode="debye_waller"),
            solver=SolverConfig(algorithm=MSAlgorithm.MI, parity_mode=ParityMode.LEGACY_COMPAT),
        )
        res = run_ped_from_atoms(clu, cfg, th, ph, lmaxt_override=11)
        err_l2 = l2_rel_err(old_cross, res.cross_section)
        corr = pearson_r(old_cross, res.cross_section)
        resid = res.cross_section - old_cross

        # Row 1: cluster x-z side view
        ax_top = axes[0, col]
        _plot_cluster_side(
            ax_top,
            clu.atoms.get_positions(),
            list(clu.atoms.get_chemical_symbols()),
            clu.absorber,
        )
        ax_top.set_title(
            f"{panel_labels_top[col]} {mat} cluster ({len(clu)} atoms)",
            fontsize=10,
            pad=7,
        )

        # Row 2: polar scan overlay + signed residual on twin y-axis
        ax_bot = axes[1, col]
        ax_res = ax_bot.twinx()

        l_ref = ax_bot.plot(
            th, old_cross, color="#1a237e", lw=1.7, label="Reference MsSpec", zorder=3
        )
        l_new = ax_bot.plot(
            th,
            res.cross_section,
            color="#e65100",
            lw=1.35,
            ls="--",
            label="msspec-next (F2008+ phagen + MI)",
            zorder=4,
        )
        l_dif = ax_res.plot(
            th,
            resid,
            color="#00897b",
            lw=0.95,
            alpha=0.85,
            label="ΔI = I_next − I_ref",
            zorder=2,
        )
        ax_res.axhline(0.0, color="#00897b", lw=0.6, ls=":", alpha=0.5, zorder=1)

        y_lo = float(np.min([np.min(old_cross), np.min(res.cross_section)]))
        y_hi = float(np.max([np.max(old_cross), np.max(res.cross_section)]))
        y_span = max(y_hi - y_lo, 1e-12)
        ax_bot.set_ylim(y_lo - 0.08 * y_span, y_hi + 0.24 * y_span)

        max_res = max(float(np.max(np.abs(resid))), 1e-12)
        ax_res.set_ylim(-2.8 * max_res, 2.8 * max_res)
        ax_res.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax_res.yaxis.get_offset_text().set_fontsize(7.2)
        ax_res.tick_params(axis="y", labelsize=7.5, colors="#00695c")
        if col == 3:
            ax_res.set_ylabel("ΔI (a.u.)", fontsize=9, color="#00695c")

        ax_bot.set_title(
            f"{panel_labels_bot[col]} {mat} {level} ({ke:.1f} eV)",
            fontsize=10,
            pad=12,
        )
        ax_bot.set_xlabel("Polar angle θ (°)", fontsize=9)
        if col == 0:
            ax_bot.set_ylabel("Cross section (a.u.)", fontsize=9)
            shared_lines = l_ref + l_new + l_dif
        ax_bot.tick_params(labelsize=8)
        ax_bot.grid(alpha=0.22, lw=0.6)

        ax_bot.text(
            0.03,
            0.96,
            f"L2 = {err_l2:.2e}   |   r = {corr:.9f}",
            transform=ax_bot.transAxes,
            va="top",
            ha="left",
            fontsize=7.3,
            bbox={
                "boxstyle": "round,pad=0.24",
                "facecolor": "white",
                "alpha": 0.92,
                "edgecolor": "#cfd8dc",
                "lw": 0.6,
            },
        )

    fig.legend(
        shared_lines,
        [str(ln.get_label()) for ln in shared_lines],
        loc="lower center",
        ncol=3,
        fontsize=9.0,
        frameon=True,
        framealpha=0.95,
        edgecolor="#cfd8dc",
        bbox_to_anchor=(0.5, 0.008),
    )
    fig.tight_layout(rect=(0.0, 0.055, 1.0, 1.0), h_pad=3.2, w_pad=2.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def main() -> None:
    out = Path(__file__).resolve().parent / "reports" / "v0.0.7_parity_audit.png"
    generate_parity_figure(out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
