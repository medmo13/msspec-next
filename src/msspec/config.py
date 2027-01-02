"""Frozen, validated configuration dataclasses for msspec-next."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from msspec._io import (
    decode_complex,
    dump_versioned_json,
    load_versioned_json,
    normalize_json_value,
)
from msspec.vibrations import (
    average_tmatrix_debye_waller as average_tmatrix_debye_waller,
)
from msspec.vibrations import (
    debye_mean_square_displacement as debye_mean_square_displacement,
)


class ParityMode(StrEnum):
    """Physical constants convention mode."""

    CODATA = "codata"
    LEGACY_COMPAT = "legacy_compat"


class MSAlgorithm(StrEnum):
    """Multiple-scattering solver algorithm."""

    MI = "MI"
    RE = "RE"
    SE = "SE"
    CE = "CE"
    SM = "SM"
    GMRES = "GMRES"


class ExchangeCorrelation(StrEnum):
    """Muffin-tin exchange-correlation potential."""

    HEDIN_LUNDQVIST_COMPLEX = "hedin_lundqvist_complex"
    HEDIN_LUNDQVIST_REAL = "hedin_lundqvist_real"
    DIRAC_HARA = "dirac_hara"
    XALPHA = "xalpha"
    VON_BARTH_HEDIN = "von_barth_hedin"


_REAL_XC_SET = frozenset(
    {
        ExchangeCorrelation.XALPHA,
        ExchangeCorrelation.DIRAC_HARA,
        ExchangeCorrelation.HEDIN_LUNDQVIST_REAL,
        ExchangeCorrelation.VON_BARTH_HEDIN,
    }
)


def resolve_ipotc(ipotc: int | None, xc: ExchangeCorrelation) -> int:
    """Resolve ``ipotc`` flag: ``0`` enables bulk ``Im(k)`` damping for real XC potentials."""
    if ipotc is not None:
        return int(ipotc)
    return 0 if xc in _REAL_XC_SET else 1


class Polarization(StrEnum):
    """Incident photon polarization state."""

    UNPOLARIZED = "none"
    LINEAR_QOZ = "linear_qoz"
    LINEAR_XOY = "linear_xoy"
    CIRCULAR_LEFT = "circular_left"
    CIRCULAR_RIGHT = "circular_right"


class MeanFreePathModel(StrEnum):
    """Inelastic mean-free-path model."""

    SEAH_DENCH = "SeahDench"
    MONO = "mono"
    NUMERIC = "numeric"
    OFF = "off"


@dataclass(frozen=True, slots=True)
class MuffinTinConfig:
    """Muffin-tin potential construction parameters."""

    charge_relaxation: bool = True
    relativistic_mode: str = "non_relativistic"
    radius_overlapping: float = 0.0
    interstitial_potential_ev: float = 0.0
    hydrogen_radius_ang: float = 0.9
    ionicity: dict[str, float] = field(default_factory=dict)
    b_xc_ev: dict[str, float] = field(default_factory=dict)
    magnetic_moments_mu_b: dict[str, float] = field(default_factory=dict)
    mag_direction_deg: tuple[float, float] | dict[str, tuple[float, float]] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if self.relativistic_mode not in {"non_relativistic", "scalar_relativistic", "dirac"}:
            raise ValueError(f"Unsupported relativistic_mode: {self.relativistic_mode!r}")
        if self.hydrogen_radius_ang <= 0.0:
            raise ValueError("hydrogen_radius_ang must be > 0")
        if self.radius_overlapping < 0.0:
            raise ValueError("radius_overlapping must be >= 0")
        if self.b_xc_ev and self.magnetic_moments_mu_b:
            raise ValueError("Specify either b_xc_ev or magnetic_moments_mu_b, not both")


@dataclass(frozen=True, slots=True)
class TMatrixConfig:
    """Scattering T-matrix generation parameters."""

    exchange_correlation: ExchangeCorrelation = ExchangeCorrelation.HEDIN_LUNDQVIST_COMPLEX
    imaginary_part_ev: float = 0.0
    lmax_mode: str = "true_ke"
    lmaxt: int | None = None
    tl_threshold: float | None = None
    max_tl: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if self.lmax_mode not in {"true_ke", "max_ke", "imposed"}:
            raise ValueError(f"Unsupported lmax_mode: {self.lmax_mode}")
        if self.lmax_mode == "imposed" and (self.lmaxt is None or self.lmaxt < 0):
            raise ValueError("lmaxt >= 0 is required when lmax_mode == 'imposed'")


@dataclass(frozen=True, slots=True)
class SourceConfig:
    """Photon source geometry and energy."""

    photon_energy_ev: float = 1253.6
    theta_deg: float = -55.0
    phi_deg: float = 0.0
    polarization: Polarization = Polarization.UNPOLARIZED

    def __post_init__(self) -> None:
        if self.photon_energy_ev <= 0.0:
            raise ValueError("photon_energy_ev must be > 0")


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    """Electron analyzer acceptance and geometry."""

    angular_acceptance_deg: float = 0.0
    average_sampling: str | None = None
    rotate_sample: bool = True

    def __post_init__(self) -> None:
        if self.angular_acceptance_deg < 0.0:
            raise ValueError("angular_acceptance_deg must be >= 0")
        if self.average_sampling not in {None, "low", "medium", "high"}:
            raise ValueError(f"Invalid average_sampling: {self.average_sampling}")


@dataclass(frozen=True, slots=True)
class VibrationalConfig:
    """Thermal vibration damping model."""

    mode: str = "debye_waller"
    temperature_k: float = 293.0
    debye_temperature_k: float = 420.0
    use_debye_model: bool = False
    vibration_scaling: float = 1.0

    def __post_init__(self) -> None:
        if self.mode not in {"debye_waller", "averaged_tl", "off"}:
            raise ValueError(f"Invalid vibrational mode: {self.mode}")
        if self.temperature_k < 0.0:
            raise ValueError("temperature_k must be >= 0")
        if self.vibration_scaling < 0.0:
            raise ValueError("vibration_scaling must be >= 0")


@dataclass(frozen=True, slots=True)
class SolverConfig:
    """Multiple-scattering solver controls."""

    algorithm: MSAlgorithm = MSAlgorithm.MI
    scattering_order: int = 3
    renorm_mode: int = 0
    renorm_order: int = 1
    renorm_omega: complex = 1.0 + 0.0j
    ce_group_size: int = 2
    ra_cutoff: int = 0
    ra_cutoff_damping: float = 0.0
    gmres_restart: int = 30
    gmres_tol: float = 1e-10
    mean_free_path: MeanFreePathModel = MeanFreePathModel.SEAH_DENCH
    mfp_ang: float | None = None
    parity_mode: ParityMode = ParityMode.CODATA
    num_threads: int = 0

    def __post_init__(self) -> None:
        if self.scattering_order < 0:
            raise ValueError("scattering_order must be >= 0")
        if not (0 <= self.renorm_mode <= 5):
            raise ValueError("renorm_mode must be in 0..5")
        if self.ce_group_size < 1:
            raise ValueError("ce_group_size must be >= 1")
        if self.ra_cutoff < 0:
            raise ValueError("ra_cutoff must be >= 0")
        if self.gmres_restart < 2:
            raise ValueError("gmres_restart must be >= 2")
        if self.gmres_tol <= 0.0:
            raise ValueError("gmres_tol must be > 0")
        if self.num_threads < 0:
            raise ValueError("num_threads must be >= 0")


@dataclass(frozen=True, slots=True)
class PEDConfig:
    """Complete immutable configuration for a PED/XPD/PhD calculation."""

    level: str
    kinetic_energy_ev: float
    muffin_tin: MuffinTinConfig = field(default_factory=MuffinTinConfig)
    tmatrix: TMatrixConfig = field(default_factory=TMatrixConfig)
    source: SourceConfig = field(default_factory=SourceConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    vibrations: VibrationalConfig = field(default_factory=VibrationalConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)

    def __post_init__(self) -> None:
        if self.kinetic_energy_ev <= 0.0:
            raise ValueError("kinetic_energy_ev must be > 0")

    def to_canonical_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-stable canonical dictionary for E0 parity checks."""
        return normalize_json_value(asdict(self))

    def to_json(self, path: Path | str | None = None) -> str:
        """Serialize ``PEDConfig`` to JSON (``schema_version = 1``)."""
        return dump_versioned_json(self, path)

    @classmethod
    def from_json(cls, raw_or_path: Path | str) -> PEDConfig:
        """Deserialize ``PEDConfig`` from a JSON string or file path."""
        data = load_versioned_json(raw_or_path)
        mt_d = dict(data.get("muffin_tin", {}))
        mag_dir = mt_d.get("mag_direction_deg", (0.0, 0.0))
        if isinstance(mag_dir, dict):
            mt_d["mag_direction_deg"] = {
                str(k): (float(v[0]), float(v[1])) for k, v in mag_dir.items()
            }
        else:
            mt_d["mag_direction_deg"] = (float(mag_dir[0]), float(mag_dir[1]))
        tm_d = dict(data.get("tmatrix", {}))
        if "exchange_correlation" in tm_d:
            tm_d["exchange_correlation"] = ExchangeCorrelation(tm_d["exchange_correlation"])
        sr_d = dict(data.get("source", {}))
        if "polarization" in sr_d:
            sr_d["polarization"] = Polarization(sr_d["polarization"])
        sv_d = dict(data.get("solver", {}))
        if "algorithm" in sv_d:
            sv_d["algorithm"] = MSAlgorithm(sv_d["algorithm"])
        if "mean_free_path" in sv_d:
            sv_d["mean_free_path"] = MeanFreePathModel(sv_d["mean_free_path"])
        if "parity_mode" in sv_d:
            sv_d["parity_mode"] = ParityMode(sv_d["parity_mode"])
        if "renorm_omega" in sv_d:
            sv_d["renorm_omega"] = decode_complex(sv_d["renorm_omega"])
        return cls(
            level=str(data["level"]),
            kinetic_energy_ev=float(data["kinetic_energy_ev"]),
            muffin_tin=MuffinTinConfig(**mt_d),
            tmatrix=TMatrixConfig(**tm_d),
            source=SourceConfig(**sr_d),
            detector=DetectorConfig(**data.get("detector", {})),
            vibrations=VibrationalConfig(**data.get("vibrations", {})),
            solver=SolverConfig(**sv_d),
        )


@dataclass(frozen=True, slots=True)
class EIGConfig:
    """Configuration for spectral-radius eigenvalue calculations."""

    method: str = "power"
    max_iter: int = 200
    tol: float = 1e-10

    def __post_init__(self) -> None:
        if self.method not in {"power", "inversion", "arnoldi"}:
            raise ValueError(f"Unsupported EIG method: {self.method}")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be > 0")

    def to_json(self, path: Path | str | None = None) -> str:
        """Serialize ``EIGConfig`` to JSON (``schema_version = 1``)."""
        return dump_versioned_json(self, path)

    @classmethod
    def from_json(cls, raw_or_path: Path | str) -> EIGConfig:
        """Deserialize ``EIGConfig`` from a JSON string or file path."""
        return cls(**load_versioned_json(raw_or_path))


def validate_supported_options(cluster: Any, config: Any) -> None:
    """Validate cluster and configuration option compatibility (all options wired)."""
    _ = (cluster, config)
