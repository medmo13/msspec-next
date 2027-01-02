"""Frozen-potential structural R-factor optimization backed by TMatrixData / PotentialCache."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

from msspec.adjoint import adjoint_ped_loss_and_grad
from msspec.cluster import Cluster
from msspec.config import PEDConfig
from msspec.ped import run_ped
from msspec.phagen import PotentialCache
from msspec.phagen_bridge import RadialData, TMatrixData
from msspec.results import PEDResult
from msspec.rfactor import pearson_r, r1, r2, r_pendry

FitMetric = Literal["r_pendry", "r1", "r2", "pearson_r"]


@dataclass(frozen=True, slots=True)
class FitResult:
    """Result returned by :func:`fit_structure`."""

    params: NDArray[np.float64]
    r_factor: float
    metric: FitMetric
    success: bool
    n_eval: int
    best_result: PEDResult
    best_cluster: Cluster | list[tuple[Cluster, float]]
    message: str


def _score_curve(
    metric: FitMetric,
    exp_x: NDArray[np.float64],
    exp_y: NDArray[np.float64],
    calc_y: NDArray[np.float64],
    v0i: float,
) -> float:
    if metric == "r_pendry":
        return r_pendry(exp_x, exp_y, calc_y, v0i=v0i)
    if metric == "r1":
        return r1(exp_y, calc_y)
    if metric == "r2":
        return r2(exp_y, calc_y)
    if metric == "pearson_r":
        return 1.0 - pearson_r(exp_y, calc_y)
    raise ValueError(f"Unsupported fit metric: {metric!r}")


def _eval_model(
    model: Cluster | list[tuple[Cluster, float]],
    atom_types_fn: Callable[[Cluster], NDArray[np.int32]],
    tmatrix: TMatrixData,
    radial: RadialData,
    config: PEDConfig,
    th: NDArray[np.float64],
    ph: NDArray[np.float64],
    z_surf: float | None,
) -> PEDResult:
    if isinstance(model, Cluster):
        return run_ped(
            model,
            atom_types_fn(model),
            tmatrix,
            radial,
            config,
            th,
            ph,
            z_surf=z_surf,
        )
    weights = np.array([item[1] for item in model], dtype=np.float64)
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0:
        raise ValueError("Multi-emitter weights must sum to > 0")
    weights = weights / w_sum
    res0 = run_ped(
        model[0][0],
        atom_types_fn(model[0][0]),
        tmatrix,
        radial,
        config,
        th,
        ph,
        z_surf=z_surf,
    )
    direct = weights[0] * res0.direct_signal
    cross = weights[0] * res0.cross_section
    for (clu, _), w in zip(model[1:], weights[1:], strict=True):
        ri = run_ped(
            clu,
            atom_types_fn(clu),
            tmatrix,
            radial,
            config,
            th,
            ph,
            z_surf=z_surf,
        )
        direct = direct + float(w) * ri.direct_signal
        cross = cross + float(w) * ri.cross_section
    return PEDResult(
        theta_deg=res0.theta_deg,
        phi_deg=res0.phi_deg,
        direct_signal=direct,
        cross_section=cross,
        algorithm=res0.algorithm,
        energy_ev=res0.energy_ev,
    )


def fit_structure(
    build_cluster: Callable[[NDArray[np.float64]], Cluster | list[tuple[Cluster, float]]],
    params0: ArrayLike,
    exp_x: ArrayLike,
    exp_y: ArrayLike,
    config: PEDConfig,
    *,
    theta_deg: ArrayLike,
    phi_deg: ArrayLike,
    tmatrix: TMatrixData | None = None,
    radial: RadialData | None = None,
    potential_cache: PotentialCache | None = None,
    atom_types_fn: Callable[[Cluster], NDArray[np.int32]] | None = None,
    metric: FitMetric = "r_pendry",
    v0i: float = 4.0,
    method: str = "Nelder-Mead",
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    maxiter: int = 80,
    z_surf: float | None = None,
    use_adjoint: bool = False,
    coords_jac_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
) -> FitResult:
    """Minimize an R-factor against ``exp_y`` using a frozen muffin-tin T-matrix.

    Parameters
    ----------
    build_cluster
        Maps a 1D parameter vector to either a single :class:`Cluster` or a
        weighted slab emitter list ``[(Cluster, weight), ...]``.
    tmatrix, radial
        Precomputed frozen scattering tables reused on every geometry evaluation.
    potential_cache
        Optional :class:`PotentialCache` used to evaluate ``(tmatrix, radial)``
        once before optimization when ``tmatrix``/``radial`` are omitted.
    use_adjoint
        When ``True``, uses exact ``O(1)`` adjoint coordinate gradients via
        :func:`adjoint_ped_loss_and_grad` (defaults ``method`` to ``"L-BFGS-B"``
        with ``jac=True``).
    """
    p0 = np.asarray(params0, dtype=np.float64).copy()
    ex = np.asarray(exp_x, dtype=np.float64)
    ey = np.asarray(exp_y, dtype=np.float64)
    th = np.asarray(theta_deg, dtype=np.float64)
    ph = np.asarray(phi_deg, dtype=np.float64)
    if p0.ndim != 1 or p0.size == 0:
        raise ValueError("params0 must be a non-empty 1D array")
    if ex.shape != ey.shape or ex.shape != th.shape or th.shape != ph.shape:
        raise ValueError("exp_x, exp_y, theta_deg, and phi_deg must share the same shape")

    if tmatrix is None or radial is None:
        if potential_cache is None:
            raise ValueError("Provide either (tmatrix, radial) or potential_cache")
        bundle = potential_cache.eval_scalar(
            config.kinetic_energy_ev,
            lmaxt_override=config.tmatrix.lmaxt,
        )
        tmatrix, radial = bundle.tmatrix, bundle.radial

    def _default_atypes(clu: Cluster) -> NDArray[np.int32]:
        uniq = sorted({int(z) for z in clu.atoms.get_atomic_numbers()})
        z_map = {z: i + 1 for i, z in enumerate(uniq)}
        return np.array([z_map[int(z)] for z in clu.atoms.get_atomic_numbers()], dtype=np.int32)

    at_fn = _default_atypes if atom_types_fn is None else atom_types_fn
    assert tmatrix is not None and radial is not None
    tm_frozen = tmatrix
    rd_frozen = radial

    best_score = float("inf")
    best_params = p0.copy()
    best_res: PEDResult | None = None
    best_model: Cluster | list[tuple[Cluster, float]] | None = None
    n_eval = 0

    if use_adjoint:
        eff_method = "L-BFGS-B" if method == "Nelder-Mead" else method
        ey_norm2 = max(float(np.sum(ey * ey)), 1e-30)

        def _smooth_loss(calc_y: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            diff = calc_y - ey
            return float(np.sum(diff * diff) / ey_norm2), (2.0 * diff / ey_norm2)

        def _obj_and_grad(p: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            nonlocal best_score, best_params, best_res, best_model, n_eval
            n_eval += 1
            p_arr = np.asarray(p, dtype=np.float64)
            model = build_cluster(p_arr)
            if not isinstance(model, Cluster):
                raise ValueError("use_adjoint=True requires build_cluster to return a Cluster")
            adj = adjoint_ped_loss_and_grad(
                model,
                at_fn(model),
                tm_frozen,
                rd_frozen,
                config,
                th,
                ph,
                loss_fn=_smooth_loss,
                z_surf=z_surf,
            )
            res = PEDResult(
                theta_deg=th,
                phi_deg=ph,
                direct_signal=adj.direct_signal,
                cross_section=adj.cross_section,
                algorithm="MI-adjoint",
                energy_ev=config.kinetic_energy_ev,
            )
            score = adj.loss
            if score < best_score:
                best_score = score
                best_params = p_arr.copy()
                best_res = res
                best_model = model
            if coords_jac_fn is not None:
                dr_dp = np.asarray(coords_jac_fn(p_arr), dtype=np.float64)
                grad_p = np.einsum("ij,ijk->k", adj.grad_coords, dr_dp)
            else:
                eps = 1e-6
                grad_p = np.zeros(p_arr.size, dtype=np.float64)
                for k_idx in range(p_arr.size):
                    pp = p_arr.copy()
                    pm = p_arr.copy()
                    pp[k_idx] += eps
                    pm[k_idx] -= eps
                    mp = build_cluster(pp)
                    mm = build_cluster(pm)
                    assert isinstance(mp, Cluster) and isinstance(mm, Cluster)
                    dr = (mp.atoms.get_positions() - mm.atoms.get_positions()) / (2.0 * eps)
                    grad_p[k_idx] = float(np.sum(adj.grad_coords * dr))
            return score, np.ascontiguousarray(grad_p, dtype=np.float64)

        lbfgs_opts: dict[str, float | int] = {"maxiter": int(maxiter)}
        if eff_method.upper() in ("L-BFGS-B", "BFGS"):
            lbfgs_opts["gtol"] = 1e-10
        if eff_method.upper() == "L-BFGS-B":
            lbfgs_opts["ftol"] = 1e-15
        opt = minimize(
            _obj_and_grad,
            p0,
            method=eff_method,
            jac=True,
            bounds=bounds,
            options=lbfgs_opts,
        )
        assert best_res is not None and best_model is not None
        final_r = _score_curve(metric, ex, ey, best_res.cross_section, v0i)
        return FitResult(
            params=best_params,
            r_factor=float(final_r),
            metric=metric,
            success=bool(opt.success),
            n_eval=n_eval,
            best_result=best_res,
            best_cluster=best_model,
            message=str(opt.message),
        )

    def _objective(p: NDArray[np.float64]) -> float:
        nonlocal best_score, best_params, best_res, best_model, n_eval
        n_eval += 1
        p_arr = np.asarray(p, dtype=np.float64)
        model = build_cluster(p_arr)
        res = _eval_model(model, at_fn, tm_frozen, rd_frozen, config, th, ph, z_surf)
        score = _score_curve(metric, ex, ey, res.cross_section, v0i)
        if score < best_score:
            best_score = score
            best_params = p_arr.copy()
            best_res = res
            best_model = model
        return score

    opt = minimize(
        _objective,
        p0,
        method=method,
        bounds=bounds,
        options={"maxiter": int(maxiter)},
    )
    assert best_res is not None and best_model is not None
    return FitResult(
        params=best_params,
        r_factor=float(best_score),
        metric=metric,
        success=bool(opt.success),
        n_eval=n_eval,
        best_result=best_res,
        best_cluster=best_model,
        message=str(opt.message),
    )
