"""Versioned JSON and HDF5 serialization helpers (schema_version = 1)."""

from __future__ import annotations

import json
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


def normalize_json_value(obj: Any) -> Any:
    """Convert dataclasses, Enums, complex numbers, and tuples into JSON-safe values."""
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, complex):
        return {"real": obj.real, "imag": obj.imag}
    if isinstance(obj, dict):
        return {str(k): normalize_json_value(v) for k, v in sorted(obj.items())}
    if isinstance(obj, (list, tuple)):
        return [normalize_json_value(x) for x in obj]
    return obj


def decode_complex(obj: Any) -> complex:
    """Decode a ``{'real': ..., 'imag': ...}`` mapping or scalar into ``complex``."""
    if isinstance(obj, dict):
        if "real" in obj and "imag" in obj:
            return complex(float(obj["real"]), float(obj["imag"]))
        raise ValueError(f"Expected complex mapping with 'real'/'imag', got {obj!r}")
    if isinstance(obj, complex):
        return obj
    return complex(float(obj), 0.0)


def dump_versioned_json(obj: Any, path: Path | str | None = None) -> str:
    """Serialize dataclass ``obj`` with ``schema_version = 1``; optionally write to ``path``."""
    payload = normalize_json_value(asdict(obj))
    payload["schema_version"] = SCHEMA_VERSION
    text = json.dumps(payload, indent=2, sort_keys=True)
    if path is not None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return text


def load_versioned_json(raw_or_path: Path | str) -> dict[str, Any]:
    """Load and validate a ``schema_version = 1`` JSON string or file path."""
    if isinstance(raw_or_path, Path):
        data = json.loads(raw_or_path.read_text(encoding="utf-8"))
    else:
        s = str(raw_or_path).strip()
        if s.startswith("{"):
            data = json.loads(s)
        else:
            data = json.loads(Path(s).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected top-level JSON object")
    ver = data.pop("schema_version", SCHEMA_VERSION)
    if int(ver) != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version={ver!r}; expected {SCHEMA_VERSION}")
    return data
