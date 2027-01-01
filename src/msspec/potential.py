"""External spin-resolved potential interface and SCF 3d white-line potential builder."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols
from numpy.typing import ArrayLike, NDArray

from msspec._capi import get_capi, pack_ext_pot_desc, raise_for_capi_error
from msspec._common import resolve_site_mag_direction_deg
from msspec._io import SCHEMA_VERSION
from msspec.cluster import Cluster, seteqs_cluster
from msspec.config import PEDConfig
from msspec.data import parse_level
from msspec.phagen import (
    _EDGE_TO_HOLE,
    RY_TO_EV,
    build_cg_matrix,
    compute_lsda_bxc_profile,
    solve_dirac_magnetic_tmatrix,
)
from msspec.phagen_bridge import DiracTMatrixData


@dataclass(frozen=True, slots=True)
class SitePotential:
    """Spherical spin-polarized muffin-tin potential for one chemical species (Rydberg units).

    Sign convention matches ``phagen_scatter_dirac``:
      ``V_up = V_avg - B_xc`` (majority spin ``m_s = +1/2`` lowered by positive ``B_xc``)
      ``V_dn = V_avg + B_xc`` (minority spin ``m_s = -1/2`` raised by positive ``B_xc``)
    """

    symbol: str
    z_nuc: int
    r_mesh_bohr: NDArray[np.float64]
    v_avg_ry: NDArray[np.float64]
    b_xc_ry: NDArray[np.float64]
    r_mt_bohr: float

    def __post_init__(self) -> None:
        r = np.asarray(self.r_mesh_bohr, dtype=np.float64)
        v = np.asarray(self.v_avg_ry, dtype=np.float64)
        b = np.asarray(self.b_xc_ry, dtype=np.float64)
        if r.ndim != 1 or r.size < 8:
            raise ValueError(f"r_mesh_bohr must be 1D with at least 8 points, got shape {r.shape}")
        if v.shape != r.shape or b.shape != r.shape:
            raise ValueError("v_avg_ry and b_xc_ry must have the same shape as r_mesh_bohr")
        if not (np.all(np.isfinite(r)) and np.all(np.isfinite(v)) and np.all(np.isfinite(b))):
            raise ValueError("Non-finite values in SitePotential arrays")
        if r[0] <= 0.0 or np.any(np.diff(r) <= 0.0):
            raise ValueError("r_mesh_bohr must be strictly positive and strictly increasing")
        if self.r_mt_bohr <= 0.0 or not np.isfinite(self.r_mt_bohr):
            raise ValueError(f"r_mt_bohr must be positive and finite, got {self.r_mt_bohr}")
        if self.z_nuc < 0 or self.z_nuc > 100:
            raise ValueError(f"z_nuc must be in 0..100, got {self.z_nuc}")

    @property
    def v_up_ry(self) -> NDArray[np.float64]:
        """Majority-spin potential ``V_avg - B_xc`` (Ry)."""
        return self.v_avg_ry - self.b_xc_ry

    @property
    def v_dn_ry(self) -> NDArray[np.float64]:
        """Minority-spin potential ``V_avg + B_xc`` (Ry)."""
        return self.v_avg_ry + self.b_xc_ry

    @classmethod
    def from_v_up_v_dn(
        cls,
        symbol: str,
        z_nuc: int,
        r_mesh_bohr: ArrayLike,
        v_up_ry: ArrayLike,
        v_dn_ry: ArrayLike,
        r_mt_bohr: float,
    ) -> SitePotential:
        """Construct a ``SitePotential`` from spin-resolved ``(V_up, V_dn)`` potentials."""
        r = np.ascontiguousarray(r_mesh_bohr, dtype=np.float64)
        vu = np.ascontiguousarray(v_up_ry, dtype=np.float64)
        vd = np.ascontiguousarray(v_dn_ry, dtype=np.float64)
        if vu.shape != r.shape or vd.shape != r.shape:
            raise ValueError("v_up_ry and v_dn_ry must match r_mesh_bohr shape")
        return cls(
            symbol=symbol,
            z_nuc=int(z_nuc),
            r_mesh_bohr=r,
            v_avg_ry=np.ascontiguousarray(0.5 * (vu + vd), dtype=np.float64),
            b_xc_ry=np.ascontiguousarray(0.5 * (vd - vu), dtype=np.float64),
            r_mt_bohr=float(r_mt_bohr),
        )

    @classmethod
    def from_v_avg_b_xc(
        cls,
        symbol: str,
        z_nuc: int,
        r_mesh_bohr: ArrayLike,
        v_avg_ry: ArrayLike,
        b_xc_ry: ArrayLike,
        r_mt_bohr: float,
    ) -> SitePotential:
        """Construct a ``SitePotential`` from ``(V_avg, B_xc)`` potentials."""
        return cls(
            symbol=symbol,
            z_nuc=int(z_nuc),
            r_mesh_bohr=np.ascontiguousarray(r_mesh_bohr, dtype=np.float64),
            v_avg_ry=np.ascontiguousarray(v_avg_ry, dtype=np.float64),
            b_xc_ry=np.ascontiguousarray(b_xc_ry, dtype=np.float64),
            r_mt_bohr=float(r_mt_bohr),
        )


@dataclass(frozen=True, slots=True)
class SpinResolvedPotential:
    """External DFT/KKR or SCF spin-resolved muffin-tin potential collection."""

    sites: dict[str, SitePotential]
    v_con_ry: float = 0.0
    e_fermi_ry: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.sites:
            raise ValueError("SpinResolvedPotential.sites must not be empty")
        if not (np.isfinite(self.v_con_ry) and np.isfinite(self.e_fermi_ry)):
            raise ValueError("v_con_ry and e_fermi_ry must be finite")

    def to_hdf5(self, path: Path | str) -> Path:
        """Serialize spin-resolved site potentials to HDF5 for DFT/KKR interchange."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out, "w") as h5:
            h5.attrs["v_con_ry"] = float(self.v_con_ry)
            h5.attrs["e_fermi_ry"] = float(self.e_fermi_ry)
            h5.attrs["msspec_schema_version"] = SCHEMA_VERSION
            h5.attrs["metadata_json"] = json.dumps(self.metadata, sort_keys=True)
            grp = h5.create_group("sites")
            for key, site in self.sites.items():
                sg = grp.create_group(key)
                sg.attrs["symbol"] = site.symbol
                sg.attrs["z_nuc"] = int(site.z_nuc)
                sg.attrs["r_mt_bohr"] = float(site.r_mt_bohr)
                sg.create_dataset("r_mesh_bohr", data=site.r_mesh_bohr)
                sg.create_dataset("v_avg_ry", data=site.v_avg_ry)
                sg.create_dataset("b_xc_ry", data=site.b_xc_ry)
        return out

    @classmethod
    def from_hdf5(cls, path: Path | str) -> SpinResolvedPotential:
        """Load a ``SpinResolvedPotential`` previously written with ``to_hdf5``."""
        with h5py.File(Path(path), "r") as h5:
            v_con_ry = float(np.asarray(h5.attrs["v_con_ry"]).item())
            e_fermi_ry = float(np.asarray(h5.attrs["e_fermi_ry"]).item())
            meta_raw = str(h5.attrs.get("metadata_json", "{}"))
            sites: dict[str, SitePotential] = {}
            grp = h5["sites"]
            assert isinstance(grp, h5py.Group)
            for key in grp:
                sg = grp[key]
                assert isinstance(sg, h5py.Group)
                sites[str(key)] = SitePotential(
                    symbol=str(sg.attrs["symbol"]),
                    z_nuc=int(np.asarray(sg.attrs["z_nuc"]).item()),
                    r_mesh_bohr=np.asarray(sg["r_mesh_bohr"], dtype=np.float64),
                    v_avg_ry=np.asarray(sg["v_avg_ry"], dtype=np.float64),
                    b_xc_ry=np.asarray(sg["b_xc_ry"], dtype=np.float64),
                    r_mt_bohr=float(np.asarray(sg.attrs["r_mt_bohr"]).item()),
                )
        return cls(
            sites=sites,
            v_con_ry=v_con_ry,
            e_fermi_ry=e_fermi_ry,
            metadata=json.loads(meta_raw),
        )


@dataclass(frozen=True, slots=True)
class ScfPotentialResult:
    """Diagnostics returned by ``build_scf_3d_potential``."""

    e_fermi_ev: float
    m_spin_scf_mu_b: float
    n_holes_3d: float
    exchange_splitting_ev: float
    n_iters: int
    converged: bool
    dos_energies_ev: NDArray[np.float64]
    dos_up: NDArray[np.float64]
    dos_dn: NDArray[np.float64]


def compute_dirac_tmatrix_from_potential(
    cluster: Cluster,
    potential: SpinResolvedPotential,
    config: PEDConfig,
    e_ry: float,
    *,
    lmaxt_override: int | None = None,
    nr_limit: bool = False,
) -> tuple[Cluster, NDArray[np.int32], DiracTMatrixData]:
    """Compute magnetic Dirac T-matrix and ``irreg_mag`` from an external potential."""
    _, l0i, _, xray_name = parse_level(config.level)
    ihole = _EDGE_TO_HOLE.get(xray_name.strip().lower())
    if ihole is None:
        raise ValueError(f"Unsupported core-hole edge: {xray_name!r}")

    lmaxt = (
        int(lmaxt_override)
        if lmaxt_override is not None
        else (int(config.tmatrix.lmaxt) if config.tmatrix.lmaxt is not None else 3)
    )
    if lmaxt < 0:
        raise ValueError(f"lmaxt must be >= 0, got {lmaxt}")

    gamma_ry = float(config.tmatrix.imaginary_part_ev) / RY_TO_EV
    pos_orig = cluster.atoms.get_positions().astype(np.float64)
    z_orig = cluster.atoms.get_atomic_numbers().astype(np.int32)
    uj2_orig = (
        np.zeros(len(cluster), dtype=np.float64)
        if cluster.mean_square_vibration is None
        else np.asarray(cluster.mean_square_vibration, dtype=np.float64)
    )
    origin = pos_orig[cluster.absorber].copy()
    perm_src = [cluster.absorber] + [i for i in range(len(cluster)) if i != cluster.absorber]
    atoms_abs0 = Atoms(numbers=z_orig[perm_src], positions=pos_orig[perm_src] - origin)
    labels_abs0 = (
        tuple(cluster.site_labels[i] for i in perm_src) if cluster.site_labels is not None else None
    )
    clu_abs0 = Cluster(
        atoms=atoms_abs0,
        absorber=0,
        mean_square_vibration=uj2_orig[perm_src],
        site_labels=labels_abs0,
    )

    # Group atom types by (Z, label) so per-label SitePotential & AFM sublattices stay distinct
    _ = seteqs_cluster(clu_abs0)
    z_sorted = z_orig[perm_src]
    labels_sorted = (
        tuple(cluster.site_labels[i] for i in perm_src)
        if cluster.site_labels is not None
        else tuple(chemical_symbols[int(zv)] for zv in z_sorted)
    )
    unique_keys: list[tuple[int, str]] = []
    grp_list: list[int] = []
    for z_val, lbl in zip(z_sorted, labels_sorted, strict=True):
        key = (int(z_val), str(lbl))
        if key not in unique_keys:
            unique_keys.append(key)
        grp_list.append(unique_keys.index(key) + 1)
    grp_arr = np.asarray(grp_list, dtype=np.int32)
    n_types = len(unique_keys)
    z_types = np.asarray([k[0] for k in unique_keys], dtype=np.int32)

    site_list: list[SitePotential] = []
    for zi, lbl in unique_keys:
        sym = chemical_symbols[zi]
        if lbl in potential.sites:
            site = potential.sites[lbl]
        elif sym in potential.sites:
            site = potential.sites[sym]
        else:
            matches = [s for s in potential.sites.values() if s.z_nuc == zi]
            if not matches:
                raise KeyError(
                    f"No SitePotential provided for site {lbl!r} / element {sym!r} (Z={zi})"
                )
            site = matches[0]
        site_list.append(site)

    nr_max = max(int(s.r_mesh_bohr.size) for s in site_list)
    nr_type = np.asarray([int(s.r_mesh_bohr.size) for s in site_list], dtype=np.int32)
    r_mt_arr = np.asarray([float(s.r_mt_bohr) for s in site_list], dtype=np.float64)
    r_mesh_f = np.zeros((nr_max, n_types), dtype=np.float64, order="F")
    v_avg_f = np.zeros((nr_max, n_types), dtype=np.float64, order="F")
    b_xc_f = np.zeros((nr_max, n_types), dtype=np.float64, order="F")
    for ityp, site in enumerate(site_list):
        nr_i = int(site.r_mesh_bohr.size)
        r_mesh_f[:nr_i, ityp] = site.r_mesh_bohr
        v_avg_f[:nr_i, ityp] = site.v_avg_ry
        b_xc_f[:nr_i, ityp] = site.b_xc_ry

    th_m_rad = np.zeros(n_types, dtype=np.float64)
    ph_m_rad = np.zeros(n_types, dtype=np.float64)
    for ityp, (zi, lbl) in enumerate(unique_keys):
        sym = chemical_symbols[zi]
        th_d, ph_d = resolve_site_mag_direction_deg(config.muffin_tin.mag_direction_deg, lbl, sym)
        th_m_rad[ityp] = float(np.deg2rad(th_d))
        ph_m_rad[ityp] = float(np.deg2rad(ph_d))

    nk_tot = 2 * lmaxt + 1
    nch_max = 2 * (lmaxt + 1) * (lmaxt + 1)
    lmax_type_arr = np.zeros(n_types, dtype=np.int32)
    tl_raw = np.zeros((nk_tot, n_types), dtype=np.complex128, order="F")
    t_mag_raw = np.zeros((nch_max, nch_max, n_types), dtype=np.complex128, order="F")
    rad_raw = np.zeros(2, dtype=np.complex128)
    irreg_mag_raw = np.zeros((nch_max, nch_max), dtype=np.complex128, order="F")

    capi = get_capi()
    k_re, k_im = capi.ffi.new("double *"), capi.ffi.new("double *")
    desc, _keep = pack_ext_pot_desc(
        capi,
        n_types=n_types,
        nr_max=nr_max,
        lmaxt=lmaxt,
        ihole=ihole,
        l0i=l0i,
        e_ry=float(e_ry),
        vcon_re_ry=float(potential.v_con_ry),
        vcon_im_ry=float(gamma_ry),
        z_types=z_types,
        nr_type=nr_type,
        r_mt_bohr=r_mt_arr,
        r_mesh_bohr=r_mesh_f,
        v_avg_ry=v_avg_f,
        b_xc_ry=b_xc_f,
        theta_m_rad=th_m_rad,
        phi_m_rad=ph_m_rad,
        use_nr_limit=1 if nr_limit else 0,
    )
    ierr = int(
        capi.lib.msspec_phagen_compute_dirac_from_potential(
            desc,
            capi.ffi.cast("int32_t *", lmax_type_arr.ctypes.data),
            k_re,
            k_im,
            capi.ffi.cast("double _Complex *", tl_raw.ctypes.data),
            capi.ffi.cast("double _Complex *", t_mag_raw.ctypes.data),
            capi.ffi.cast("double _Complex *", rad_raw.ctypes.data),
            capi.ffi.cast("double _Complex *", irreg_mag_raw.ctypes.data),
        )
    )
    raise_for_capi_error("msspec_phagen_compute_dirac_from_potential", ierr, capi)

    dmat = DiracTMatrixData(
        k_wave=complex(float(k_re[0]), float(k_im[0])),
        lmax_type=lmax_type_arr,
        tl_kappa=np.asfortranarray(tl_raw, dtype=np.complex128),
        n_types=n_types,
        lmax_global=lmaxt,
        rad_minus=complex(rad_raw[0]),
        rad_plus=complex(rad_raw[1]),
        irreg_minus=0.0j,
        irreg_plus=0.0j,
        t_mat_mag=np.asfortranarray(t_mag_raw, dtype=np.complex128),
        irreg_mag=np.asfortranarray(irreg_mag_raw, dtype=np.complex128),
    )
    return clu_abs0, grp_arr, dmat


def _spin_resolved_d_dos(
    r_mesh: NDArray[np.float64],
    v_avg_ry: NDArray[np.float64],
    b_xc_ry: NDArray[np.float64],
    energies_ev: NDArray[np.float64],
    z_nuc: int,
    p_up_d: NDArray[np.float64],
    p_dn_d: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute spin-resolved 3d partial DOS (states/eV/atom) from unitary S_d(E) derivative."""
    n_e = energies_ev.size
    s_all = np.empty((n_e, 10, 10), dtype=np.complex128)
    eye10 = np.eye(10, dtype=np.complex128)
    for idx, e_ev in enumerate(energies_ev):
        t_mat = solve_dirac_magnetic_tmatrix(
            r_mesh, v_avg_ry, b_xc_ry, float(e_ev) / RY_TO_EV, lmax=2, z_nuc=z_nuc
        )
        t_d = t_mat[8:18, 8:18]
        # Unconjugated solve_dirac_magnetic_tmatrix uses t = (e^{2i*delta} - 1)/(2i) with
        # optical theorem Im(-t) = t^dagger t, so S = I - 2i*t = e^{-2i*delta} is strictly unitary.
        s_all[idx] = eye10 - 2.0j * t_d

    ds_de = np.gradient(s_all, energies_ev, axis=0)
    dos_up = np.empty(n_e, dtype=np.float64)
    dos_dn = np.empty(n_e, dtype=np.float64)
    inv_2pi = 1.0 / (2.0 * np.pi)
    for idx in range(n_e):
        # Wigner-Smith time-delay matrix Q = +i * S^dagger * dS/dE (eigenvalues = +2 d(delta)/dE)
        q_mat = 1.0j * (s_all[idx].conj().T @ ds_de[idx])
        dos_up[idx] = max(0.0, float(np.real(np.trace(p_up_d @ q_mat))) * inv_2pi)
        dos_dn[idx] = max(0.0, float(np.real(np.trace(p_dn_d @ q_mat))) * inv_2pi)
    return dos_up, dos_dn


def _find_fermi_for_holes(
    energies_ev: NDArray[np.float64],
    dos_tot: NDArray[np.float64],
    target_holes: float,
) -> float:
    """Return E_F (eV) such that integral_{E_F}^{E_max} dos_tot(E) dE == target_holes."""
    cum_from_top = np.zeros_like(energies_ev)
    for i in range(energies_ev.size - 2, -1, -1):
        de = energies_ev[i + 1] - energies_ev[i]
        cum_from_top[i] = cum_from_top[i + 1] + 0.5 * (dos_tot[i] + dos_tot[i + 1]) * de
    if target_holes >= cum_from_top[0]:
        return float(energies_ev[0])
    if target_holes <= 0.0:
        return float(energies_ev[-1])
    # cum_from_top is monotonically decreasing; reverse for np.interp
    return float(np.interp(target_holes, cum_from_top[::-1], energies_ev[::-1]))


def build_scf_3d_potential(
    symbol: str = "Fe",
    z_nuc: int | None = None,
    *,
    target_moment_mu_b: float = 2.2,
    target_d_holes: float = 3.39,
    r_mt_bohr: float = 2.35,
    nr: int = 400,
    screening_length_bohr: float = 0.672,
    max_iter: int = 40,
    tol: float = 1e-3,
) -> tuple[SpinResolvedPotential, ScfPotentialResult]:
    """Build a self-consistent spin-polarized 3d white-line muffin-tin potential.

    Models a localized 3d shape resonance above ``V_con = 0`` (screened atomic potential
    calibrated for Fe-like 3d transition metals) and iterates a radial LSDA exchange field
    ``B_xc(r)`` via the spin-resolved Dirac ``d``-channel Wigner-Smith partial DOS until
    the occupied spin moment and unoccupied 3d hole count converge to
    ``(target_moment_mu_b, target_d_holes)``.
    """
    z_val = int(atomic_numbers[symbol]) if z_nuc is None else int(z_nuc)
    if target_d_holes <= 0.0 or target_d_holes >= 10.0:
        raise ValueError(f"target_d_holes must be in (0, 10), got {target_d_holes}")
    if r_mt_bohr <= 0.0 or nr < 50:
        raise ValueError("r_mt_bohr must be > 0 and nr >= 50")

    r_mesh = np.linspace(r_mt_bohr / nr, r_mt_bohr, nr, dtype=np.float64)
    v_raw = -2.0 * float(z_val) / r_mesh * np.exp(-r_mesh / float(screening_length_bohr))
    v_avg = np.ascontiguousarray(v_raw - v_raw[-1], dtype=np.float64)

    # Smooth spherical valence density (normalized to 24 e- inside R_MT for Fe-like radial LSDA)
    rho_core = 18.0 * (r_mesh / 0.18) ** 2 * np.exp(-r_mesh / 0.12)
    rho_val = 8.0 * (r_mesh / 0.75) ** 3 * np.exp(-r_mesh / 0.38)
    raw_rho = rho_core + rho_val
    rho_4pir2 = raw_rho * ((float(z_val) - 2.0) / float(np.trapezoid(raw_rho, r_mesh)))

    # Base radial LSDA shape (peak exchange field scaled self-consistently to match target_moment)
    b_shape = compute_lsda_bxc_profile(
        r_mesh, rho_4pir2, r_mt_bohr, target_moment_mu_b if target_moment_mu_b != 0.0 else 1.0
    )
    if target_moment_mu_b == 0.0:
        b_shape = np.zeros_like(r_mesh)

    # Spin-projection matrices in the (kappa, mu) d-block (indices 8..17) from the FULL
    # orthogonal Clebsch-Gordan matrix (columns 0:n_sc are m_s=+1/2, n_sc:2*n_sc are m_s=-1/2).
    cg_full = build_cg_matrix(2)
    n_sc = cg_full.shape[0] // 2
    mask_up = np.zeros(2 * n_sc, dtype=np.float64)
    mask_dn = np.zeros(2 * n_sc, dtype=np.float64)
    mask_up[:n_sc] = 1.0
    mask_dn[n_sc:] = 1.0
    p_up_d = (cg_full @ np.diag(mask_up) @ cg_full.T)[8:18, 8:18]
    p_dn_d = (cg_full @ np.diag(mask_dn) @ cg_full.T)[8:18, 8:18]

    e_grid = np.linspace(0.4, 16.0, 157, dtype=np.float64)
    scale = 1.0 if target_moment_mu_b != 0.0 else 0.0
    e_f = float(e_grid[e_grid.size // 2])
    m_calc = 0.0
    dos_up = np.zeros_like(e_grid)
    dos_dn = np.zeros_like(e_grid)
    converged = False
    n_iters = 0
    b_xc = np.zeros_like(r_mesh)

    # Check whether the d-resonance sits inside e_grid and compute normalization to 10 3d states
    dos_u0, dos_d0 = _spin_resolved_d_dos(r_mesh, v_avg, b_xc, e_grid, z_val, p_up_d, p_dn_d)
    raw_int = float(np.trapezoid(dos_u0 + dos_d0, e_grid))
    dos_norm = (10.0 / raw_int) if raw_int > 1.0 else 1.0

    for it in range(1, max_iter + 1):
        n_iters = it
        b_xc = np.ascontiguousarray(scale * b_shape, dtype=np.float64)
        dos_up, dos_dn = _spin_resolved_d_dos(r_mesh, v_avg, b_xc, e_grid, z_val, p_up_d, p_dn_d)
        dos_up = dos_up * dos_norm
        dos_dn = dos_dn * dos_norm
        dos_tot = dos_up + dos_dn

        e_f = _find_fermi_for_holes(e_grid, dos_tot, target_d_holes)
        occ_mask = e_grid <= e_f
        if int(np.count_nonzero(occ_mask)) >= 2:
            m_calc = float(np.trapezoid((dos_up - dos_dn)[occ_mask], e_grid[occ_mask]))
        else:
            m_calc = 0.0

        if target_moment_mu_b == 0.0:
            converged = True
            break
        err = m_calc - target_moment_mu_b
        if abs(err) <= tol:
            converged = True
            break
        # Damped multiplicative update (larger scale shifts V_up down -> raises m_calc)
        if abs(m_calc) > 1e-3 and m_calc * target_moment_mu_b > 0.0:
            factor = float(np.clip(target_moment_mu_b / m_calc, 0.5, 2.0))
            scale = scale * (0.4 + 0.6 * factor)
        else:
            scale = scale + (0.25 if err * target_moment_mu_b < 0.0 else -0.1)
        scale = float(np.clip(scale, 0.0, 5.0))

    # Measure effective exchange splitting between majority and minority 3d peaks
    e_pk_up = float(e_grid[int(np.argmax(dos_up))])
    e_pk_dn = float(e_grid[int(np.argmax(dos_dn))])
    splitting_ev = abs(e_pk_dn - e_pk_up)

    site = SitePotential.from_v_avg_b_xc(symbol, z_val, r_mesh, v_avg, b_xc, r_mt_bohr)
    pot = SpinResolvedPotential(
        sites={symbol: site},
        v_con_ry=0.0,
        e_fermi_ry=e_f / RY_TO_EV,
        metadata={
            "model": "scf_3d_whitel_line_lsda",
            "target_moment_mu_b": float(target_moment_mu_b),
            "target_d_holes": float(target_d_holes),
            "screening_length_bohr": float(screening_length_bohr),
            "scale_lsda": float(scale),
            "exchange_splitting_ev": float(splitting_ev),
            "converged": bool(converged),
            "n_iters": int(n_iters),
        },
    )
    diag = ScfPotentialResult(
        e_fermi_ev=float(e_f),
        m_spin_scf_mu_b=float(m_calc),
        n_holes_3d=float(target_d_holes),
        exchange_splitting_ev=float(splitting_ev),
        n_iters=int(n_iters),
        converged=bool(converged),
        dos_energies_ev=e_grid,
        dos_up=dos_up,
        dos_dn=dos_dn,
    )
    return pot, diag
