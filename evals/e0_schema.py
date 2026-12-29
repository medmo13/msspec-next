"""E0: Input-equivalence canonical schema diff gate."""

from __future__ import annotations

import json
import math
from typing import Any

from msspec.config import PEDConfig


def diff_canonical_dicts(
    ref: dict[str, Any],
    cand: dict[str, Any],
    prefix: str = "",
    rtol: float = 1e-12,
    atol: float = 1e-12,
) -> list[str]:
    """Return human-readable mismatches between two canonical config dictionaries."""
    diffs: list[str] = []
    keys = sorted(set(ref.keys()) | set(cand.keys()))
    for k in keys:
        path = f"{prefix}.{k}" if prefix else k
        if k not in ref:
            diffs.append(f"EXTRA key {path}: {cand[k]!r}")
            continue
        if k not in cand:
            diffs.append(f"MISSING key {path}: {ref[k]!r}")
            continue
        rv, cv = ref[k], cand[k]
        if isinstance(rv, dict) and isinstance(cv, dict):
            diffs.extend(diff_canonical_dicts(rv, cv, prefix=path, rtol=rtol, atol=atol))
        elif (
            isinstance(rv, (int, float))
            and isinstance(cv, (int, float))
            and not isinstance(rv, bool)
        ):
            if not math.isclose(float(rv), float(cv), rel_tol=rtol, abs_tol=atol):
                diffs.append(f"VALUE mismatch {path}: ref={rv!r} vs cand={cv!r}")
        elif rv != cv:
            diffs.append(f"VALUE mismatch {path}: ref={rv!r} vs cand={cv!r}")
    return diffs


def run_e0() -> dict[str, object]:
    """Self-test E0 canonical schema round-trip and mismatch detection."""
    cfg_a = PEDConfig(level="2p3/2", kinetic_energy_ev=1199.32)
    d_a = cfg_a.to_canonical_dict()
    d_a_rt = json.loads(json.dumps(d_a))
    same_diffs = diff_canonical_dicts(d_a, d_a_rt)

    # Deliberately introduce VINT = 10.0 vs 0.0 (the exact legacy drift root cause)
    d_b = json.loads(json.dumps(d_a))
    d_b["muffin_tin"]["interstitial_potential_ev"] = 10.0
    vint_diffs = diff_canonical_dicts(d_a, d_b)

    passed = (len(same_diffs) == 0) and any(
        "interstitial_potential_ev" in msg for msg in vint_diffs
    )
    return {
        "tier": "E0",
        "name": "input_equivalence_schema",
        "passed": passed,
        "roundtrip_diffs": len(same_diffs),
        "vint_mismatch_caught": len(vint_diffs) == 1,
    }
