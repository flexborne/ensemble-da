"""Observations: error covariance R, perturbed observation ensembles, per-time observation records."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .covariance import check_symmetric


def check_indices(indices, n=None) -> np.ndarray:
    """Observed state indices as a flat integer array; with n, each must lie in 0..n-1. Fractional
    values are not truncated and negative ones would select from the end silently, so both fail."""
    idx = np.asarray(indices)
    if idx.size and (not np.issubdtype(idx.dtype, np.integer) or (n is not None and (idx.min() < 0 or idx.max() >= n))):
        raise ValueError('observation indices must be integers' + (f' in 0..{n - 1}' if n is not None else ''))
    return idx.astype(int, copy=False).ravel()


def check_operator(H, n, p) -> np.ndarray:
    """Observation operator with one row per observation: (p,) indices in 0..n-1 or a (p, n) matrix
    (another row count would broadcast silently against y and R)."""
    H = check_indices(H, n) if np.ndim(H) == 1 else np.asarray(H, dtype=float)
    if H.shape[0] != p:
        raise ValueError(f'the observation operator has {H.shape[0]} rows for {p} observations')
    return H


def check_observation_covariance(R, p) -> np.ndarray:
    """R as a symmetric (p, p) float array. R must be positive definite: the perturbed observations factorize
    it (and so reject an indefinite R); without perturbations it is used as given."""
    R = np.asarray(R, dtype=float)
    if R.shape != (p, p):                            # a vector R would broadcast silently
        raise ValueError(f'observation covariance must be ({p}, {p}), got {R.shape}')
    return check_symmetric(R, 'observation covariance')


def observation_covariance(measurement_std, representativeness_std=0.0, n_obs=None) -> np.ndarray:
    """Diagonal observation-error covariance R = diag(sigma_meas^2 + sigma_repr^2).

    Measurement and representativeness errors are independent contributions given separately,
    per observation (arrays of length p) or as scalars broadcast to `n_obs` observations.
    For a log-transformed analysis the standard deviations are in log space (e.g. ln GSD).
    """
    var = np.asarray(measurement_std, dtype=float) ** 2 + np.asarray(representativeness_std, dtype=float) ** 2
    return np.diag(np.broadcast_to(var, (n_obs,)) if n_obs is not None else np.atleast_1d(var))


def perturbed_observations(y, R, n_members, rng) -> np.ndarray:
    """Observation ensemble (p, M): y plus N(0, R) perturbations (stochastic EnKF)."""
    y = np.asarray(y, dtype=float).ravel()
    L = np.linalg.cholesky(np.asarray(R, dtype=float))
    return y[:, None] + L @ rng.standard_normal((y.size, n_members))


def observation_ensemble(y, R, n_members, perturb, rng) -> np.ndarray:
    """y + N(0, R) per member (stochastic EnKF; rng a Generator or a seed), or y repeated."""
    return perturbed_observations(y, R, n_members, np.random.default_rng(rng)) if perturb else \
        np.repeat(y[:, None], n_members, axis=1)


@dataclass(frozen=True, eq=False)
class Observations:
    """Observations at one time: values y (p,), observed state indices (p,), error covariance R (p, p)."""

    values: np.ndarray
    indices: np.ndarray
    covariance: np.ndarray

    def __post_init__(self):
        values = np.asarray(self.values, dtype=float).ravel()
        indices = check_indices(self.indices)
        if indices.size != values.size:
            raise ValueError(f'{indices.size} indices for {values.size} observation values')
        cov = check_observation_covariance(self.covariance, values.size)
        object.__setattr__(self, 'values', values)
        object.__setattr__(self, 'indices', indices)
        object.__setattr__(self, 'covariance', cov)

    @classmethod
    def empty(cls) -> 'Observations':
        return cls(np.empty(0), np.empty(0, dtype=int), np.empty((0, 0)))
