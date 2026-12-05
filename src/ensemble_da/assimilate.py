"""High-level analysis step on plain arrays: forecast ensemble + observations -> analysis ensemble.

Observations given as state indices are analysed from the two covariance blocks they need,
C_xy = rho_xy * cov(x, Hx) and C_yy = rho_yy * cov(Hx, Hx), never the full state covariance (the same
operations as run_sequential); a matrix operator acts on the localized covariance B (analysis_update).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag

from .analysis import analysis_update, apply_operator, diagnostics, solve_innovation
from .covariance import Localization, anomalies, check_localization, cross_covariance, estimate_covariance
from .observations import check_indices, check_observation_covariance, check_operator, perturbed_observations
from .transform import check_transform, to_space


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
    Zf = to_space(Xf, transform)
    if y.size == 0:                                   # nothing to assimilate: empty innovation and residual
        return AssimilationResult(analysis=Xf.copy(), diagnostics=diagnostics(Zf, Zf, y, y))

    z = to_space(y, transform)
    R = check_observation_covariance(observation_covariance, y.size)
    check_localization(localization, Zf.shape[0])
    Y = _observation_ensemble(z, R, Xf.shape[1], perturb, rng)
    if H.ndim == 1:                                   # indices: the two covariance blocks only
        H = check_operator(H, Zf.shape[0], y.size)
        A = anomalies(Zf)
        C_xy = cross_covariance(A, A[H])
        if localization is not None:
            C_xy *= (localization.block(np.arange(Zf.shape[0]), H) if isinstance(localization, Localization)
                     else np.asarray(localization)[:, H])
        Za = Zf + C_xy @ solve_innovation(C_xy[H] + R, Y - Zf[H])
    else:                                             # a matrix operator acts on the localized covariance B
        B = estimate_covariance(Zf)
        if localization is not None:
            B = B * (localization.matrix() if isinstance(localization, Localization) else np.asarray(localization))
        Za = analysis_update(B, H, Y, R, Zf)
    Xa = np.exp(Za) if transform == 'log' else Za
    innovation, residual = (z - apply_operator(H, Z.mean(axis=1)) for Z in (Zf, Za))
    return AssimilationResult(analysis=Xa, diagnostics=diagnostics(Zf, Za, innovation, residual))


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
    K = len(ensembles)
    if len(observations) != K or (times is not None and len(times) != K):
        raise ValueError('need one Observations record (and one time, if given) per ensemble')
    n, M = ensembles[-1].shape
    if any(e.shape != (n, M) for e in ensembles):
        raise ValueError('all window ensembles must have the same (n, M) shape')
    idx = [check_indices(o.indices, n) for o in observations]
    Zt = to_space(ensembles[-1], transform)           # the target state
    y = np.concatenate([o.values for o in observations])
    if y.size == 0:                                   # nothing to assimilate: empty innovation and residual
        return AssimilationResult(analysis=ensembles[-1].copy(),
                                  diagnostics={**diagnostics(Zt, Zt, y, y), 'window_times': K})
    z = to_space(y, transform)
    R = block_diag(*[o.covariance for o in observations])
    check_localization(localization, n)
    # forecast values of the observations (p, M); the other components of earlier times take no part
    Yf = to_space(np.vstack([e[i] for e, i in zip(ensembles, idx)]), transform)
    D = anomalies(Yf)
    C_xy, C_yy = cross_covariance(anomalies(Zt), D), cross_covariance(D, D)
    if localization is not None:                      # rows: the target time; columns: the observations
        comp = np.concatenate(idx)
        k = np.concatenate([np.full(i.size, j) for j, i in enumerate(idx)])
        t = None if times is None else np.asarray(times, dtype=float)
        target_t, obs_t = (None, None) if t is None else (np.full(n, t[-1]), t[k])
        rows = np.arange(n)
        C_xy *= localization.block(rows, comp, target_t, obs_t, (rows[:, None] == comp) & (k == K - 1))
        C_yy *= localization.block(comp, comp, obs_t, obs_t, (comp[:, None] == comp) & (k[:, None] == k))
    U = solve_innovation(C_yy + R, _observation_ensemble(z, R, M, perturb, rng) - Yf)
    Za = Zt + C_xy @ U
    analysis = np.exp(Za) if transform == 'log' else Za
    innovation = z - Yf.mean(axis=1)                  # the analysed observation values are Yf + C_yy U
    return AssimilationResult(analysis=analysis, diagnostics={
        **diagnostics(Zt, Za, innovation, innovation - C_yy @ U.mean(axis=1)), 'window_times': K})
