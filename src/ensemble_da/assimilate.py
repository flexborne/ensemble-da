"""High-level analysis step on plain arrays: forecast ensemble + observations -> analysis ensemble.

Observations given as state indices are analysed from the two covariance blocks they need,
C_xy = rho_xy * cov(x, Hx) and C_yy = rho_yy * cov(Hx, Hx), never the full state covariance (the same
operations as run_sequential); a matrix operator acts on the localized covariance B (analysis_update).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag

from .analysis import analysis_update, diagnostics, solve_innovation, spread
from .covariance import Localization, anomalies, cross_covariance, estimate_covariance
from .observations import check_indices, check_observation_covariance, perturbed_observations
from .transform import check_transform, to_log


@dataclass
class AssimilationResult:
    """Analysis ensemble (n, M) in the input space, plus diagnostics in the analysis space."""

    analysis: np.ndarray
    diagnostics: dict


def assimilate(forecast_ensemble, observations, observation_operator, observation_covariance, *,
               localization=None, transform='none', perturb=True, rng=None) -> AssimilationResult:
    """One ensemble Kalman analysis step. No files and no forecast model are involved.

    forecast_ensemble      : (n, M) forecast states, M >= 2.
    observations           : (p,) observed values y.
    observation_operator   : (p,) indices of the observed state components, or a (p, n) matrix H.
    observation_covariance : (p, p) error covariance R, in the analysis space
                             (for transform='log': the covariance of log y).
    localization           : optional Localization, or an (n, n) matrix rho; B = rho * cov(Xf).
    transform              : 'none', or 'log' to analyse positive quantities as log-normal. A matrix H
                             then acts on log x (it observes a weighted geometric mean).
    perturb, rng           : stochastic EnKF perturbations y + N(0, R); rng is a Generator or a seed.
    Diagnostics (analysis space): innovation and residual RMS of the ensemble mean, spreads, sizes.
    """
    check_transform(transform)
    Xf = np.asarray(forecast_ensemble, dtype=float)
    y = np.asarray(observations, dtype=float).ravel()
    H = np.asarray(observation_operator)
    Zf = to_log(Xf) if transform == 'log' else Xf
    if y.size == 0:                                   # nothing to assimilate
        return AssimilationResult(analysis=Xf.copy(), diagnostics=diagnostics(Zf, Zf, y, H))

    z = to_log(y) if transform == 'log' else y
    R = check_observation_covariance(observation_covariance, y.size)
    Y = _observation_ensemble(z, R, Xf.shape[1], perturb, rng)
    if H.ndim == 1:                                   # indices: the two covariance blocks only
        H = check_indices(H, Zf.shape[0])
        A = anomalies(Zf)
        C_xy = cross_covariance(A, A[H])
        if localization is not None:
            C_xy *= (localization.block(np.arange(Zf.shape[0]), H) if isinstance(localization, Localization)
                     else np.asarray(localization)[:, H])
        Za = Zf + C_xy @ solve_innovation(C_xy[H] + R, Y - Zf[H])
    else:                                             # a matrix operator acts on the localized covariance
        B = estimate_covariance(Zf)
        if localization is not None:
            B = B * (localization.matrix() if isinstance(localization, Localization) else np.asarray(localization))
        Za = analysis_update(B, H, Y, R, Zf)
    Xa = np.exp(Za) if transform == 'log' else Za
    return AssimilationResult(analysis=Xa, diagnostics=diagnostics(Zf, Za, z, H))


def _observation_ensemble(z, R, M, perturb, rng) -> np.ndarray:
    """y + N(0, R) per member (stochastic EnKF), or y repeated."""
    return perturbed_observations(z, R, M, np.random.default_rng(rng)) if perturb else np.repeat(z[:, None], M, axis=1)


def assimilate_window(ensembles, observations, times=None, *, localization=None,
                      transform='none', perturb=True, rng=None) -> AssimilationResult:
    """Smoother analysis of the last time of a window, using the observations at every window time.

    ensembles    : K forecast ensembles (n, M) at the window times, the target time last.
    observations : K Observations records (empty ones allowed); errors at different times are
                   independent, so R is block-diagonal.
    times        : K window times; temporal localization is applied only when they are given.
    localization : a Localization with per-component coordinates (rows are (component, time) pairs).
    Returns the analysis (n, M) at the target time; a one-time window is an ordinary filter step.
    n_state and the spreads describe that target state; innovation and residual RMS cover every
    observation in the window.
    """
    check_transform(transform)
    observations, ensembles = list(observations), [np.asarray(e, dtype=float) for e in ensembles]
    if len(ensembles) != len(observations) or not ensembles:
        raise ValueError('need one Observations record per ensemble, and at least one time')
    n, M = ensembles[-1].shape
    if any(e.shape != (n, M) for e in ensembles):
        raise ValueError('all window ensembles must have the same (n, M) shape')
    K = len(ensembles)
    idx = [check_indices(o.indices, n) for o in observations]
    Z = [to_log(e) if transform == 'log' else e for e in ensembles]
    y = np.concatenate([o.values for o in observations])
    if y.size == 0:                                   # nothing to assimilate
        return AssimilationResult(analysis=ensembles[-1].copy(), diagnostics={
            **diagnostics(Z[-1], Z[-1], y, np.empty(0, dtype=int)), 'window_times': K})
    z = to_log(y) if transform == 'log' else y
    R = block_diag(*[o.covariance for o in observations])
    Yf = np.vstack([Zk[i] for Zk, i in zip(Z, idx, strict=True)])     # forecast observed values (p, M)
    D = anomalies(Yf)
    C_xy, C_yy = cross_covariance(anomalies(Z[-1]), D), cross_covariance(D, D)
    if localization is not None:                      # rows: the target time; columns: the observations
        comp = np.concatenate(idx)
        k = np.concatenate([np.full(i.size, j) for j, i in enumerate(idx)])
        t = None if times is None else np.asarray(times, dtype=float)
        target_t, obs_t = (None, None) if t is None else (np.full(n, t[-1]), t[k])
        rows = np.arange(n)
        C_xy *= localization._factors(rows, comp, target_t, obs_t, (rows[:, None] == comp) & (k == K - 1))
        C_yy *= localization._factors(comp, comp, obs_t, obs_t, (comp[:, None] == comp) & (k[:, None] == k))
    U = solve_innovation(C_yy + R, _observation_ensemble(z, R, M, perturb, rng) - Yf)
    Za = Z[-1] + C_xy @ U
    analysis = np.exp(Za) if transform == 'log' else Za
    diag = {**diagnostics(Yf, Yf + C_yy @ U, z, np.arange(z.size)), 'n_state': n,
            'spread_forecast': spread(Z[-1]), 'spread_analysis': spread(Za), 'window_times': K}
    return AssimilationResult(analysis=analysis, diagnostics=diag)
