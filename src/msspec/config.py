"""Frozen, validated configuration dataclasses for msspec-next."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum, StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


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
    mag_direction_deg: tuple[float, float] = (0.0, 0.0)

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
    theta_deg: float = 0.0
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
        return _normalize_for_json(asdict(self))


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


def _normalize_for_json(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, complex):
        return {"real": obj.real, "imag": obj.imag}
    if isinstance(obj, dict):
        return {str(k): _normalize_for_json(v) for k, v in sorted(obj.items())}
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_json(x) for x in obj]
    return obj


def debye_mean_square_displacement(
    atomic_numbers: Any,
    temperature_k: float,
    debye_temperature_k: float,
) -> NDArray[np.float64]:
    """Compute 1D Cartesian Debye mean-square displacement ``<u_x^2>`` (Å²).

    Evaluates:
        <u_x^2> = (3 hbar^2 / (M k_B Theta_D))
                  * [1/4 + (T/Theta_D)^2 * int_0^{Theta_D/T} x/(e^x - 1) dx]
    with exact zero-point value ``1/4`` at ``T = 0`` and ``0.0`` for empty spheres (``Z = 0``).
    """
    import numpy as np
    from ase.data import atomic_masses
    from scipy.integrate import quad

    if temperature_k < 0.0:
        raise ValueError(f"temperature_k must be >= 0, got {temperature_k}")
    if debye_temperature_k <= 0.0:
        raise ValueError(f"debye_temperature_k must be > 0, got {debye_temperature_k}")

    z_arr = np.asarray(atomic_numbers, dtype=np.int32)
    # 3 hbar^2 / (u k_B) in Å² · K (CODATA 2018 exact constants)
    hbar_j_s = 1.054571817e-34
    k_b_j_k = 1.380649e-23
    amu_kg = 1.66053906660e-27
    pref_ang2_k = (3.0 * hbar_j_s * hbar_j_s / (amu_kg * k_b_j_k)) * 1.0e20

    if temperature_k == 0.0:
        bracket = 0.25
    else:
        y = float(debye_temperature_k) / float(temperature_k)
        # Split integrand safely for large y to avoid exp overflow
        upper = min(y, 700.0)
        integral, _ = quad(
            lambda x: x / float(np.expm1(x)) if x > 1e-12 else 1.0,
            0.0,
            upper,
            epsabs=1e-12,
            epsrel=1e-12,
            limit=200,
        )
        bracket = 0.25 + (1.0 / (y * y)) * float(integral)

    out = np.zeros(z_arr.shape, dtype=np.float64)
    for idx in np.ndindex(z_arr.shape):
        z_val = int(z_arr[idx])
        if z_val > 0:
            mass_amu = float(atomic_masses[z_val])
            out[idx] = (pref_ang2_k / (mass_amu * float(debye_temperature_k))) * bracket
    return out


def validate_supported_options(cluster: Any, config: Any) -> None:
    """Fail fast with ``NotImplementedError`` if any unwired field has a non-default value."""
    for attr in ("mt_radius", "mt_radius_scale", "forward_angle", "backward_angle", "ra_cutoff"):
        if getattr(cluster, attr, None) is not None:
            raise NotImplementedError(
                f"Cluster.{attr} is not wired into the Fortran 2008+ kernel yet"
            )

    det = getattr(config, "detector", None)
    if det is not None and det.average_sampling is not None:
        raise NotImplementedError("DetectorConfig.average_sampling is not implemented yet")

    vib = getattr(config, "vibrations", None)
    if vib is not None:
        if float(vib.vibration_scaling) != 1.0:
            raise NotImplementedError(
                "VibrationalConfig.vibration_scaling != 1.0 is not implemented yet"
            )
        if vib.mode == "averaged_tl":
            raise NotImplementedError("VibrationalConfig.mode='averaged_tl' is not implemented yet")

    sol = getattr(config, "solver", None)
    if sol is not None and float(sol.ra_cutoff_damping) != 0.0:
        raise NotImplementedError("SolverConfig.ra_cutoff_damping != 0.0 is not implemented yet")
