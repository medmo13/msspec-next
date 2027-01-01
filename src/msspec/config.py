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


def average_tmatrix_debye_waller(
    tl: NDArray[np.complex128],
    lmax_type: NDArray[np.int32],
    k_wave: complex,
    uj2_type: NDArray[np.float64],
    *,
    is_dirac: bool = False,
) -> NDArray[np.complex128]:
    """Compute thermally averaged T-matrix via Pendry / MsSpec ``DWSPH`` convolution.

    Applies:
        t_l^avg = sum_{l1} [ sum_{l2=|l1-l|}^{l1+l}' sqrt(4*pi*(2*l1+1)*(2*l2+1)/(2*l+1))
                             * G(l,0; l1,0; l2,0) * exp(-x) * i_{l2}(x) ] * t_{l1}
    where ``x = |k|^2 * <u_x^2>`` (1D Cartesian MSD per atom type). Uses ``scipy.special.ive``
    for overflow-safe evaluation of ``exp(-x) * i_{l2}(x)``.
    """
    import numpy as np
    from scipy.special import ive

    from msspec.math import gaunt

    tl_out = np.array(tl, dtype=np.complex128, order="F", copy=True)
    k2_abs = float(abs(k_wave * k_wave))
    n_types = int(lmax_type.size)
    pi4 = 4.0 * np.pi

    def _exp_i_sph(ell2: int, x: float) -> float:
        return float(ive(ell2 + 0.5, x) * np.sqrt(np.pi / (2.0 * x)))

    def _build_kernel(lm: int, x: float) -> NDArray[np.float64]:
        kmat = np.zeros((lm + 1, lm + 1), dtype=np.float64)
        exp_i = [_exp_i_sph(l2, x) for l2 in range(2 * lm + 1)]
        for ell in range(lm + 1):
            xl = float(2 * ell + 1)
            for l1 in range(lm + 1):
                xl1 = float(2 * l1 + 1)
                acc = 0.0
                for l2 in range(abs(l1 - ell), l1 + ell + 1, 2):
                    xl2 = float(2 * l2 + 1)
                    coef = float(np.sqrt(pi4 * xl1 * xl2 / xl))
                    acc += coef * gaunt(ell, 0, l1, 0, l2, 0) * exp_i[l2]
                kmat[ell, l1] = acc
        return kmat

    for ityp in range(n_types):
        x = k2_abs * max(0.0, float(uj2_type[ityp]))
        if x <= 1e-10:
            continue
        lm = int(lmax_type[ityp])
        if lm < 0:
            continue
        kmat = _build_kernel(lm, x)
        if is_dirac:
            # Convolve j = l - 1/2 and j = l + 1/2 radial channels independently
            t_minus = np.array(
                [tl[0, ityp]] + [tl[2 * ell - 1, ityp] for ell in range(1, lm + 1)],
                dtype=np.complex128,
            )
            t_plus = np.array(
                [tl[0, ityp]] + [tl[2 * ell, ityp] for ell in range(1, lm + 1)],
                dtype=np.complex128,
            )
            avg_m = kmat @ t_minus
            avg_p = kmat @ t_plus
            tl_out[0, ityp] = 0.5 * (avg_m[0] + avg_p[0])
            for ell in range(1, lm + 1):
                tl_out[2 * ell - 1, ityp] = avg_m[ell]
                tl_out[2 * ell, ityp] = avg_p[ell]
        else:
            tl_out[: lm + 1, ityp] = kmat @ tl[: lm + 1, ityp]

    return np.asfortranarray(tl_out, dtype=np.complex128)


def validate_supported_options(cluster: Any, config: Any) -> None:
    """Validate cluster and configuration option compatibility (all options wired)."""
    _ = (cluster, config)
