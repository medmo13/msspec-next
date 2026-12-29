"""Snapshot frozen Tests4MsSpec oracle outputs into compact NPZ files + manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from ase.io import read

DEFAULT_SOURCE_DIR = Path(__file__).resolve().parents[2] / "Tests4MsSpec" / "data"
DEFAULT_ORACLE_DIR = Path(__file__).resolve().parent / "oracles"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_theta_scan_txt(path: Path) -> tuple[np.ndarray, dict[str, str]]:
    rows: list[list[float]] = []
    meta: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            if "=" in s:
                k, v = s.lstrip("#").split("=", 1)
                meta[k.strip()] = v.strip()
            continue
        parts = s.split()
        if len(parts) == 5:
            rows.append([float(x) for x in parts])
    if not rows:
        raise ValueError(f"No numeric rows parsed from {path}")
    return np.asarray(rows, dtype=np.float64), meta


def build_oracles(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    oracle_dir: Path = DEFAULT_ORACLE_DIR,
) -> dict[str, object]:
    """Snapshot all 20 Tests4MsSpec materials into ``oracle_dir``."""
    oracle_dir.mkdir(parents=True, exist_ok=True)
    scan_files = sorted(source_dir.glob("*_theta_scan.txt"))
    if not scan_files:
        raise FileNotFoundError(f"No *_theta_scan.txt files found in {source_dir}")

    materials: dict[str, dict[str, object]] = {}
    for scan_path in scan_files:
        mat = scan_path.name.removesuffix("_theta_scan.txt")
        data, meta = _parse_theta_scan_txt(scan_path)
        if not np.all(np.isfinite(data)):
            raise ValueError(f"Non-finite values in oracle {scan_path}")

        cluster_path = source_dir / f"{mat}_cluster.xyz"
        positions = np.empty((0, 3), dtype=np.float64)
        numbers = np.empty((0,), dtype=np.int32)
        cluster_sha = ""
        if cluster_path.exists():
            atoms = read(cluster_path)
            if isinstance(atoms, list):
                atoms = atoms[0]
            positions = np.asarray(atoms.get_positions(), dtype=np.float64)
            numbers = np.asarray(atoms.get_atomic_numbers(), dtype=np.int32)
            cluster_sha = _sha256(cluster_path)

        out_npz = oracle_dir / f"{mat}.npz"
        np.savez_compressed(
            out_npz,
            theta=data[:, 0],
            phi=data[:, 1],
            energy=data[:, 2],
            cross_section=data[:, 3],
            direct_signal=data[:, 4],
            cluster_positions=positions,
            cluster_numbers=numbers,
        )
        materials[mat] = {
            "npz": out_npz.name,
            "n_points": int(data.shape[0]),
            "n_atoms": int(numbers.shape[0]),
            "energy_ev": float(data[0, 2]),
            "theta_min": float(np.min(data[:, 0])),
            "theta_max": float(np.max(data[:, 0])),
            "cross_min": float(np.min(data[:, 3])),
            "cross_max": float(np.max(data[:, 3])),
            "direct_min": float(np.min(data[:, 4])),
            "direct_max": float(np.max(data[:, 4])),
            "level": meta.get("level", ""),
            "algorithm": meta.get("algorithm", ""),
            "source_scan_sha256": _sha256(scan_path),
            "source_cluster_sha256": cluster_sha,
        }

    manifest: dict[str, object] = {
        "source_dir": str(source_dir),
        "n_materials": len(materials),
        "materials": materials,
    }
    manifest_path = oracle_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def verify_oracle_manifest(oracle_dir: Path = DEFAULT_ORACLE_DIR) -> dict[str, object]:
    """Verify that the frozen oracle manifest exists and all referenced NPZ files are finite."""
    manifest_path = oracle_dir / "manifest.json"
    if not manifest_path.exists():
        return {"passed": False, "reason": f"Missing {manifest_path}"}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mats = manifest.get("materials", {})
    if len(mats) != 20:
        return {"passed": False, "reason": f"Expected 20 materials, found {len(mats)}"}
    for name, info in mats.items():
        npz_path = oracle_dir / str(info["npz"])
        if not npz_path.exists():
            return {"passed": False, "reason": f"Missing {npz_path} for {name}"}
        with np.load(npz_path) as d:
            for key in ("theta", "phi", "energy", "cross_section", "direct_signal"):
                if not np.all(np.isfinite(d[key])):
                    return {"passed": False, "reason": f"Non-finite {key} in {name}"}
    return {"passed": True, "n_materials": len(mats)}


if __name__ == "__main__":
    result = build_oracles()
    print(f"Built {result['n_materials']} oracle snapshots in {DEFAULT_ORACLE_DIR}")
