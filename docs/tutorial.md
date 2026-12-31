# Tutorial

This walkthrough demonstrates an end-to-end photoelectron diffraction (`PED`) calculation from an
ASE crystal structure, followed by spectral-radius (`EIG`), reliability-factor (`RFACTOR`), and
parallel parameter sweep examples.

## 1. End-to-End `Atoms → Cluster → PEDResult`

```python
import numpy as np
from ase.build import bulk

from msspec.cluster import Cluster, hemispherical_cluster
from msspec.config import (
    DetectorConfig,
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
    VibrationalConfig,
)
from msspec.ped import run_ped_from_atoms

# Build a small MgO(001) hemispherical cluster centered on a surface Mg emitter
mgo = bulk("MgO", "rocksalt", a=4.212, cubic=True)
clu: Cluster = hemispherical_cluster(mgo, planes=3, radius=4.5, emitter_symbol="Mg", emitter_plane=0)

# Configure PED calculation (Mg 2p with Mg Kα-like / Al Kα source)
cfg = PEDConfig(
    level="2p",
    kinetic_energy_ev=1199.32,
    muffin_tin=MuffinTinConfig(interstitial_potential_ev=0.0),
    source=SourceConfig(
        photon_energy_ev=1253.6,
        theta_deg=-55.0,
        phi_deg=0.0,
        polarization=Polarization.UNPOLARIZED,
    ),
    detector=DetectorConfig(rotate_sample=True),
    vibrations=VibrationalConfig(mode="debye_waller"),
    solver=SolverConfig(algorithm=MSAlgorithm.MI),
)

theta = np.linspace(-70.0, 70.0, 141)
phi = np.zeros_like(theta)

result = run_ped_from_atoms(clu, cfg, theta, phi, lmaxt_override=11)

# Persist and plot
result.to_hdf5("mgo_2p_scan.h5")
result.plot("mgo_2p_scan.png")
```

To reload a saved result without recomputing:

```python
from msspec.results import PEDResult

reloaded = PEDResult.from_hdf5("mgo_2p_scan.h5")
anisotropy = reloaded.modulation
```

## 2. Comparing Multiple-Scattering Solvers (`MI`, `SM`, `SE`, `RE`, `CE`, `GMRES`)

`msspec-next` implements six multiple-scattering solvers (`MI`, `SM`, `SE`, `RE`, `CE`, and `GMRES`).
The five scalar solvers (`MI`, `SM`, `SE`, `RE`, `CE`) run directly via `run_ped` when you already have
a `PhagenBundle` (or loaded `tmatrix.tl` / `tmatrix.rad` / `cluster.clu`); restarted `GMRES(m)` is
available on the full relativistic Dirac propagator (see §10):

```python
from msspec.config import MSAlgorithm, PEDConfig, SolverConfig
from msspec.ped import run_ped
from msspec.phagen import compute_potential_and_tmatrix

bundle = compute_potential_and_tmatrix(clu, cfg, lmaxt_override=11)

algos = [
    SolverConfig(algorithm=MSAlgorithm.MI),
    SolverConfig(algorithm=MSAlgorithm.SM, scattering_order=35),
    SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=35),
    SolverConfig(algorithm=MSAlgorithm.RE, scattering_order=8, renorm_mode=1, renorm_order=1),
    SolverConfig(algorithm=MSAlgorithm.CE, ce_group_size=5),
]

results = {}
for sc in algos:
    c = PEDConfig(
        level=cfg.level,
        kinetic_energy_ev=cfg.kinetic_energy_ev,
        muffin_tin=cfg.muffin_tin,
        source=cfg.source,
        detector=cfg.detector,
        vibrations=cfg.vibrations,
        solver=sc,
    )
    results[sc.algorithm.value] = run_ped(
        bundle.cluster, bundle.atom_types_1based, bundle.tmatrix, bundle.radial, c, theta, phi
    )
```

## 3. Spectral Radius (`EIG`)

Check convergence of the multiple-scattering series via the spectral radius `ρ(T G)`:

```python
from msspec.config import EIGConfig
from msspec.eig import run_eig

eig_res = run_eig(
    bundle.cluster,
    bundle.atom_types_1based,
    bundle.tmatrix,
    EIGConfig(max_iter=200, tol=1e-10),
    energy_ev=cfg.kinetic_energy_ev,
)
print(f"rho = {eig_res.spectral_radius:.6f}, converged = {eig_res.converged}")
```

## 4. Reliability Factors (`RFACTOR`)

Compare experimental and simulated curves using vectorized NumPy metrics:

```python
from msspec.rfactor import l2_rel_err, pearson_r, r1, r2, r_pendry, r_zanazzi_jona

ref = results["MI"].cross_section
test = results["SM"].cross_section

print("L2 rel:", l2_rel_err(ref, test))
print("Pearson r:", pearson_r(ref, test))
print("R1:", r1(ref, test))
print("R2:", r2(ref, test))
print("R_P:", r_pendry(theta, ref, test, v0i=4.0))
print("R_ZJ:", r_zanazzi_jona(theta, ref, test))
```

## 5. Pure Fortran 2008+ Numerov Radial Phase Shifts

For analytic or custom muffin-tin radial potentials in Rydberg atomic units:

```python
import numpy as np
from msspec.phagen import solve_radial_phase_shifts

r_mesh = np.linspace(1e-4, 2.0, 2000)
v_pot_ry = np.where(r_mesh <= 1.2, -1.5, 0.0)
delta, tl = solve_radial_phase_shifts(r_mesh, v_pot_ry, e_kin_ry=4.0, lmax=6)
```

## 6. Parallel Parameter Sweeps

`run_sweep` isolates each worker process with single-threaded BLAS/OpenMP environment guards so
nested thread oversubscription cannot occur:

```python
from msspec.sweep import Sweep, run_sweep

energies = Sweep(name="kinetic_energy_ev", values=(900.0, 1050.0, 1200.0))

def eval_energy(ke: float) -> float:
    c = PEDConfig(level="2p", kinetic_energy_ev=ke, source=cfg.source, solver=cfg.solver)
    res = run_ped_from_atoms(clu, c, theta, phi, lmaxt_override=11)
    return float(res.cross_section.mean())

means = run_sweep(eval_energy, list(energies.values), max_workers=2)
```

## 7. High-Level Scan Helpers, Multi-Emitter Sums, Broadening & Empty Spheres

```python
from ase.build import bulk
from msspec import (
    add_empty_spheres,
    hemispherical_cluster,
    run_ped_multi_emitter,
    scan_energy,
    scan_phi,
    scan_stereogram,
    scan_theta,
)

# 1D polar and azimuthal scans
th_res = scan_theta(clu, cfg, np.linspace(0.0, 60.0, 61), phi_deg=0.0, lmaxt_override=11)
ph_res = scan_phi(clu, cfg, 35.0, np.linspace(0.0, 360.0, 73), lmaxt_override=11)

# Fixed-angle PhD kinetic-energy scan
phd_res = scan_energy(clu, cfg, np.linspace(400.0, 800.0, 9), theta_deg=0.0, lmaxt_override=11)
phd_res.to_hdf5("mgo_phd.h5")

# 2D hemisphere scan with equal solid-angle sampling + Gaussian analyzer broadening (FWHM in deg)
stereo = scan_stereogram(clu, cfg, theta_max_deg=70.0, dtheta_deg=4.0, lmaxt_override=11)
stereo_broad = stereo.broaden(angular_acceptance_deg=3.0)

# Weighted incoherent sum over inequivalent emitter clusters
multi_res = run_ped_multi_emitter([clu, clu], [0.4, 0.6], cfg, theta, phi, lmaxt_override=11)

# Pack Z=0 empty spheres into open lattices (e.g. diamond Si, SiC, GaAs)
si_clu = hemispherical_cluster(bulk("Si", "diamond", a=5.43), planes=4, radius=6.0)
si_packed = add_empty_spheres(si_clu, min_radius_ang=0.8, max_spheres=16)
```

## 8. Matrix-Free Rehr–Albers (`ra_cutoff >= 1`) for Large Clusters

```python
from msspec.config import MSAlgorithm, PEDConfig, SolverConfig
from msspec.ped import run_ped_from_atoms

cfg_ra = PEDConfig(
    level="2p",
    kinetic_energy_ev=1199.32,
    solver=SolverConfig(algorithm=MSAlgorithm.SE, scattering_order=4, ra_cutoff=2),
)
res_ra = run_ped_from_atoms(clu, cfg_ra, theta, phi, lmaxt_override=11)
```

## 9. `XAS`, `LEED`, and `AED`

```python
from msspec import AEDConfig, LEEDConfig, XASConfig, run_xas, scan_aed_theta, scan_leed_iv

# Dipole X-ray absorption spectrum (sigma, sigma0, chi_xafs)
xas_res = run_xas(clu, XASConfig(level="2p", polarization="isotropic"), [200.0, 240.0], lmaxt_override=6)

# Elastic LEED I(V) curve
energies, iv_intensity = scan_leed_iv(clu, LEEDConfig(), [150.0, 200.0], theta_out_deg=180.0, lmaxt_override=6)

# Auger electron diffraction polar scan
aed_res = scan_aed_theta(clu, AEDConfig(kinetic_energy_ev=300.0, l_emit=0), np.linspace(0.0, 60.0, 13), lmaxt_override=6)
```

## 10. Full Relativistic Dirac (`SP-PED`, `GMRES`, `XMCD`)

Set `MuffinTinConfig(relativistic_mode="dirac")` to solve the coupled radial Dirac equations with
spin-orbit coupling and optional local exchange field `b_xc_ev` along `mag_direction_deg = (theta_m, phi_m)`.
Both `run_ped_from_atoms` and `run_xas` dispatch automatically to the Dirac drivers, and `MSAlgorithm.GMRES`
solves the relativistic scattering equation iteratively over the 4×-smaller scalar propagator `G_sc`:

```python
import numpy as np
from ase.build import bulk

from msspec.cluster import hemispherical_cluster
from msspec.config import (
    MSAlgorithm,
    MuffinTinConfig,
    PEDConfig,
    Polarization,
    SolverConfig,
    SourceConfig,
)
from msspec.ped import run_ped_from_atoms
from msspec.xas import XASConfig, run_xmcd

# Spin-polarized photoelectron diffraction (SP-PED) on Au(001) using Dirac-GMRES
au_clu = hemispherical_cluster(bulk("Au", "fcc", a=4.078, cubic=True), planes=2, radius=3.5)
cfg_sp = PEDConfig(
    level="4f",
    kinetic_energy_ev=120.0,
    muffin_tin=MuffinTinConfig(relativistic_mode="dirac"),
    source=SourceConfig(photon_energy_ev=210.0, polarization=Polarization.CIRCULAR_LEFT),
    solver=SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=30, gmres_tol=1e-10),
)
theta = np.linspace(-40.0, 40.0, 17)
sp_res = run_ped_from_atoms(au_clu, cfg_sp, theta, np.zeros_like(theta), lmaxt_override=4)
# sp_res.spin_up, sp_res.spin_down, sp_res.spin_polarization (shape (3, n_pts))

# X-ray magnetic circular dichroism (XMCD) on ferromagnetic bcc Fe(001) using radial LSDA B_xc(r)
fe_clu = hemispherical_cluster(bulk("Fe", "bcc", a=2.866, cubic=True), planes=2, radius=3.2)
xmcd_cfg_l3 = XASConfig(
    level="2p3/2",
    muffin_tin=MuffinTinConfig(
        relativistic_mode="dirac",
        magnetic_moments_mu_b={"Fe": 2.2},  # or uniform b_xc_ev={"Fe": 1.5}
        mag_direction_deg=(0.0, 0.0),
    ),
    solver=SolverConfig(algorithm=MSAlgorithm.GMRES, gmres_restart=30, gmres_tol=1e-10),
)
xmcd_cfg_l2 = XASConfig(
    level="2p1/2",
    muffin_tin=xmcd_cfg_l3.muffin_tin,
    solver=xmcd_cfg_l3.solver,
)
xmcd_l3 = run_xmcd(fe_clu, xmcd_cfg_l3, [50.0, 70.0], lmaxt_override=4)
xmcd_l2 = run_xmcd(fe_clu, xmcd_cfg_l2, [50.0, 70.0], lmaxt_override=4)

# Extract orbital and effective spin moments via Thole-Carra-Chen L2,3 sum rules
from msspec.xas import xmcd_sum_rules
moments = xmcd_sum_rules(xmcd_l3, xmcd_l2, n_holes=3.39)
# moments.m_orb_mu_b, moments.m_spin_eff_mu_b, moments.m_orb_over_m_spin
```

### Error Handling & Unsupported Options

- **`MSAlgorithm.GMRES` is Dirac-only:** Passing `MSAlgorithm.GMRES` to non-relativistic/scalar
  drivers (`run_ped`, `run_xas`, `scan_aed_theta`) raises an explicit error; use `MI`, `SM`, `SE`,
  `RE`, or `CE` in scalar mode. If Dirac `GMRES(m)` fails to reach `gmres_tol`, it returns an explicit
  non-convergence error.
- **Unimplemented enum options:** `MeanFreePathModel.MONO` and `EIGConfig(method="arnoldi")` are
  reserved placeholders that raise `NotImplementedError` rather than silently substituting another model.

See `examples/quickstart.ipynb` for a complete walkthrough covering all of the above.
