"""Generate frozen differential oracle files from legacy MsSpec for all MATRIX_CASES."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from evals.matrix.cases import MATRIX_CASES, MatrixCase, build_case_cluster

OLD_ROOT = Path(__file__).resolve().parents[3] / "build_msspec" / "msspec_python3"
OLD_PYTHON = OLD_ROOT / "_venv" / "bin" / "python"
OLD_SRC = OLD_ROOT / "src"
ORACLE_DIR = Path(__file__).resolve().parents[1] / "oracles" / "matrix_v1"

_OLD_RUNNER = r"""
import json, sys, pathlib
import numpy as np
from ase import Atoms
sys.path.insert(0, sys.argv[1])
from msspec.calculator import MSSPEC

spec = json.loads(sys.argv[2])
out_npz = sys.argv[3]
workdir = pathlib.Path(sys.argv[4])

syms = spec["symbols"]
pos = np.asarray(spec["positions"], dtype=np.float64)
atoms = Atoms(symbols=syms, positions=pos)
atoms.absorber = spec["absorber"]
uj2 = spec.get("uj2_const", 0.0)
if uj2 > 0.0:
    for a in atoms:
        a.set("mean_square_vibration", float(uj2))

pol_map = {"none": None, "linear_qoz": "linear_qOz", "linear_xoy": "linear_xOy"}
xc_map = {
    "hedin_lundqvist_complex": "hedin_lundqvist_complex",
    "hedin_lundqvist_real": "hedin_lundqvist_real",
    "dirac_hara": "dirac_hara_real",
    "xalpha": "x_alpha_real",
}
algo_map = {"MI": "inversion", "SE": "expansion", "CE": "correlation"}

(workdir / "input").mkdir(parents=True, exist_ok=True)
(workdir / "output").mkdir(parents=True, exist_ok=True)
calc = MSSPEC(
    spectroscopy="PED",
    algorithm=algo_map[spec["algorithm"]],
    polarization=pol_map[spec["polarization"]],
    folder=str(workdir),
)
calc.set_atoms(atoms)
calc.tmatrix_parameters.lmax_mode = "imposed"
calc.tmatrix_parameters.lmaxt = int(spec["lmaxt"])
calc.tmatrix_parameters.exchange_correlation = xc_map[spec["exchange_correlation"]]
calc.tmatrix_parameters.imaginery_part = float(spec["imaginary_part_ev"])
calc.muffintin_parameters.charge_relaxation = bool(spec["charge_relaxation"])
calc.muffintin_parameters.relativistic_mode = spec["relativistic_mode"]
calc.muffintin_parameters.radius_overlapping = float(spec["radius_overlapping"])
calc.muffintin_parameters.interstitial_potential = float(spec["interstitial_potential_ev"])
if spec["ionicity"]:
    calc.muffintin_parameters.ionicity = spec["ionicity"]
calc.phagen_parameters.noproto = ".true." if spec["noproto"] else ".false."
calc.source_parameters.energy = float(spec["photon_energy_ev"])
calc.source_parameters.theta = float(spec["source_theta_deg"])
calc.source_parameters.phi = float(spec["source_phi_deg"])
calc.detector_parameters.rotate = not bool(spec["rotate_sample"])
if spec["mean_free_path"] == "SeahDench":
    calc.calculation_parameters.mean_free_path = "SeahDench"
elif spec["mean_free_path"] == "numeric":
    calc.calculation_parameters.mean_free_path = float(spec["mfp_ang"])
else:
    calc.calculation_parameters.mean_free_path = None
calc.calculation_parameters.scattering_order = int(spec["scattering_order"])
if uj2 > 0.0:
    calc.calculation_parameters.vibrational_damping = "debye_waller"
else:
    calc.calculation_parameters.vibrational_damping = None

angles = np.asarray(spec["angles"], dtype=np.float64)
lvl = spec["level"]
# Legacy calculator uses e.g. '2p' or '2p3/2' and kinetic_energy override via source.energy
if spec["scan_type"] == "theta":
    data = calc.get_theta_scan(
        level=lvl,
        theta=angles,
        phi=float(spec["fixed_angle"]),
        kinetic_energy=float(spec["kinetic_energy_ev"]),
    )
else:
    data = calc.get_phi_scan(
        level=lvl,
        phi=angles,
        theta=float(spec["fixed_angle"]),
        kinetic_energy=float(spec["kinetic_energy_ev"]),
    )

# Locate results.dat, tmatrix.tl, tmatrix.rad, input.ms, spec.dat under workdir
res_matches = list(workdir.rglob("results.dat"))
if not res_matches:
    seen = [str(p) for p in workdir.rglob("*")][:20]
    raise FileNotFoundError(f"results.dat not found under {workdir}; files={seen}")
res_file = res_matches[0]
out_dir = res_file.parent
in_dir = out_dir.parent / "input"
rows = []
for ln in res_file.read_text(encoding="utf-8", errors="replace").splitlines():
    parts = ln.split()
    if len(parts) == 6 and parts[0] == "0":
        rows.append([float(x) for x in parts[1:6]])
if not rows:
    raise RuntimeError("No total-cross-section (tag '0') rows in results.dat")
arr = np.asarray(rows, dtype=np.float64)
tl_path = out_dir / "tmatrix.tl"
rad_path = out_dir / "tmatrix.rad"
in_ms = (in_dir / "input.ms").read_text(encoding="utf-8", errors="replace")
spec_dat = (in_dir / "spec.dat").read_text(encoding="utf-8", errors="replace")

np.savez_compressed(
    out_npz,
    theta=arr[:, 0],
    phi=arr[:, 1],
    ke=arr[:, 2],
    direct=arr[:, 3],
    cross=arr[:, 4],
    positions=pos,
    numbers=atoms.get_atomic_numbers(),
    tl_text=tl_path.read_text(encoding="utf-8", errors="replace"),
    rad_text=rad_path.read_text(encoding="utf-8", errors="replace"),
    input_ms=in_ms,
    spec_dat=spec_dat,
)
calc.shutdown()
"""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _run_case(case: MatrixCase) -> dict[str, object]:
    clu = build_case_cluster(
        case.name if case.builder == case.name else case.builder, case.uj2_const
    )
    spec = {
        "name": case.name,
        "symbols": list(clu.atoms.get_chemical_symbols()),
        "positions": clu.atoms.positions.tolist(),
        "absorber": int(clu.absorber),
        "uj2_const": float(case.uj2_const),
        "level": case.level,
        "kinetic_energy_ev": float(case.kinetic_energy_ev or 500.0),
        "scan_type": case.scan_type,
        "angles": list(case.angles),
        "fixed_angle": float(case.fixed_angle),
        "photon_energy_ev": float(case.photon_energy_ev),
        "source_theta_deg": float(case.source_theta_deg),
        "source_phi_deg": float(case.source_phi_deg),
        "polarization": case.polarization,
        "rotate_sample": case.rotate_sample,
        "algorithm": case.algorithm,
        "scattering_order": case.scattering_order,
        "exchange_correlation": case.exchange_correlation,
        "charge_relaxation": case.charge_relaxation,
        "relativistic_mode": case.relativistic_mode,
        "radius_overlapping": case.radius_overlapping,
        "interstitial_potential_ev": case.interstitial_potential_ev,
        "imaginary_part_ev": case.imaginary_part_ev,
        "ionicity": case.ionicity,
        "noproto": case.noproto,
        "mean_free_path": case.mean_free_path,
        "mfp_ang": case.mfp_ang,
        "lmaxt": case.lmaxt,
        "initl": case.initl,
    }
    npz_path = ORACLE_DIR / f"{case.name}.npz"
    with tempfile.TemporaryDirectory(prefix=f"old_{case.name}_") as td:
        try:
            proc = subprocess.run(
                [
                    str(OLD_PYTHON),
                    "-c",
                    _OLD_RUNNER,
                    str(OLD_SRC),
                    json.dumps(spec),
                    str(npz_path),
                    td,
                ],
                capture_output=True,
                text=True,
                timeout=90,
            )
        except subprocess.TimeoutExpired:
            return {
                "name": case.name,
                "category": case.category,
                "ok": False,
                "error": "TIMEOUT (>90s)",
            }
    if proc.returncode != 0 or not npz_path.exists():
        err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-8:]
        return {
            "name": case.name,
            "category": case.category,
            "ok": False,
            "error": "\n".join(err_tail),
        }
    data = np.load(npz_path)
    cross = np.asarray(data["cross"], dtype=np.float64)
    has_nan = bool(not np.all(np.isfinite(cross)))
    return {
        "name": case.name,
        "category": case.category,
        "ok": True,
        "n_atoms": len(clu),
        "n_pts": int(cross.size),
        "legacy_has_nan": has_nan,
        "sha256": _sha256(npz_path),
    }


def main() -> None:
    ORACLE_DIR.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    for i, case in enumerate(MATRIX_CASES, 1):
        entry = _run_case(case)
        entries.append(entry)
        tag = "OK" if entry["ok"] else "ERR"
        extra = (
            f"nan={entry.get('legacy_has_nan')}"
            if entry["ok"]
            else entry.get("error", "").splitlines()[-1][:80]
        )
        print(
            f"[{i:2d}/{len(MATRIX_CASES)}] {tag:3s} {case.name:20s} ({case.category:12s}) {extra}",
            flush=True,
        )
    manifest = {
        "n_cases": len(entries),
        "n_ok": sum(1 for e in entries if e["ok"]),
        "cases": entries,
    }
    (ORACLE_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Manifest written: {manifest['n_ok']}/{manifest['n_cases']} succeeded")


if __name__ == "__main__":
    main()
