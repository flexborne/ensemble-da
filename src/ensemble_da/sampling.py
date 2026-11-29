"""Gaussian perturbations that build an ensemble from one state, for models that cannot produce one.

The user states the error model explicitly: standard deviations, a covariance or its factor, a
Gaussian correlation over coordinates or over a regular grid, and an AR(1) correlation in time.
Every sampler draws E = A Xi with Xi ~ N(0, I), so E has covariance A A^T; nothing is fitted to
the sample afterwards. Forecast models stay outside the package.
"""
from __future__ import annotations

from functools import reduce

import numpy as np
from scipy import fft
from scipy.spatial.distance import cdist

from .assimilate import TRANSFORMS

LOG_CENTERS = ('median', 'mean')
DECAY = 6.1          # exp(-(d/L)^2) < 1e-16 beyond 6.1 correlation lengths
TOLERANCE = 1e-10    # relative asymmetry or negative eigenvalue accepted as rounding


def gaussian_covariance(coordinates, *, std, correlation_length) -> np.ndarray:
    """B_ij = s_i s_j exp(-sum_a ((x_ia - x_ja) / L_a)^2) for (n, d) or (n,) coordinates.

    correlation_length: a scalar (isotropic) or one length per coordinate axis (anisotropic).
    The Gaussian kernel needs Euclidean coordinates; for [lat, lon] use a projection or 3-D
    Cartesian points on the sphere (chord distance).
    """
    x = np.asarray(coordinates, dtype=float)
    x = (x[:, None] if x.ndim == 1 else x) / np.asarray(correlation_length, dtype=float)
    s = np.broadcast_to(np.asarray(std, dtype=float), (x.shape[0],))
    return s[:, None] * np.exp(-cdist(x, x, 'sqeuclidean')) * s[None, :]


def _covariance_factor(covariance) -> np.ndarray:
    """A with A A^T = B for a symmetric positive semi-definite B (eigendecomposition, so singular
    and zero matrices work; eigenvalues that are negative only by rounding become zero)."""
    B = np.asarray(covariance, dtype=float)
    if np.abs(B - B.T).max(initial=0.0) > TOLERANCE * np.abs(B).max(initial=0.0):
        raise ValueError('covariance must be symmetric')
    w, V = np.linalg.eigh(B)
    if w.size and w[0] < -TOLERANCE * max(w[-1], 0.0):
        raise ValueError(f'covariance is not positive semi-definite (eigenvalue {w[0]:.3g})')
    return V * np.sqrt(np.clip(w, 0.0, None))


def _axis_spectrum(n, spacing, length, periodic) -> np.ndarray:
    """Eigenvalues of a symmetric circulant matrix whose leading n x n block is the Gaussian
    correlation exp(-(d/L)^2) on n points of the axis (Dietrich & Newsam 1997). A periodic axis is
    the circle itself, with the periodized Gaussian (sum over images, unit variance); otherwise the
    axis is embedded in P >= 2(n - 1) points, far enough that the kernel has decayed at the wrap."""
    if n == 1:
        return np.ones(1)
    if periodic:
        j = np.arange(n)
        images = int(np.ceil(DECAY * length / (n * spacing))) + 1
        row = sum(np.exp(-(((j + k * n) * spacing / length) ** 2)) for k in range(-images, images + 1))
        row = row / row[0]
    else:
        P = fft.next_fast_len(2 * max(n - 1, int(np.ceil(DECAY * length / spacing))))
        j = np.arange(P)
        row = np.exp(-((np.minimum(j, P - j) * spacing / length) ** 2))
    return np.maximum(fft.fft(row).real, 0.0)       # negative only by rounding


class GaussianSampler:
    """Zero-mean Gaussian perturbations E = A Xi, Xi ~ N(0, I), with covariance A A^T.

    Built once from the error model (the factor or the grid spectra are prepared here) and reused
    for every call of `sample`.
    """

    def __init__(self, apply, noise_size, variance):
        self._apply = apply                  # white noise (noise_size, M) -> perturbations (n, M)
        self._noise_size = noise_size
        self._variance = np.asarray(variance, dtype=float)
        self._variance.flags.writeable = False

    @property
    def size(self) -> int:
        return self._variance.size

    @property
    def variance(self) -> np.ndarray:
        """Diagonal of the covariance, (n,)."""
        return self._variance

    def sample(self, n_members, *, rng=None) -> np.ndarray:
        """Perturbations (n, M); rng is a Generator or a seed."""
        rng = np.random.default_rng(rng)
        return self._apply(rng.standard_normal((self._noise_size, n_members)))

    @classmethod
    def from_std(cls, std, *, size=None) -> GaussianSampler:
        """Independent errors with standard deviations std (n,), or a scalar std for `size` components."""
        std = np.asarray(std, dtype=float)
        std = std.ravel() if size is None else np.broadcast_to(std, (size,))
        return cls(lambda Z: std[:, None] * Z, std.size, std ** 2)

    @classmethod
    def from_factor(cls, factor) -> GaussianSampler:
        """Covariance A A^T given by a factor A (n, r): low-rank, multivariate or non-stationary models."""
        A = np.array(factor, dtype=float)
        return cls(lambda Z: A @ Z, A.shape[1], np.einsum('ij,ij->i', A, A))

    @classmethod
    def from_covariance(cls, covariance) -> GaussianSampler:
        """A symmetric positive semi-definite covariance (n, n)."""
        return cls.from_factor(_covariance_factor(covariance))

    @classmethod
    def from_coordinates(cls, coordinates, *, std, correlation_length) -> GaussianSampler:
        """Gaussian correlation over scattered points; see `gaussian_covariance`."""
        return cls.from_covariance(gaussian_covariance(coordinates, std=std, correlation_length=correlation_length))

    @classmethod
    def from_grid(cls, shape, *, std, spacing, correlation_length, periodic=False) -> GaussianSampler:
        """Gaussian correlation exp(-sum_a (d_a / L_a)^2) on a regular grid of 1-3 axes, sampled exactly
        by circulant embedding with FFTs; the grid covariance matrix is never formed.

        spacing, correlation_length, periodic: scalars or one value per axis. std: a scalar, an array of
        the grid shape, or (n,) in C order. Samples are (n, M), n = prod(shape), in C order.
        """
        shape = tuple(int(s) for s in np.atleast_1d(shape))
        d, n = len(shape), int(np.prod(shape))
        spectra = [_axis_spectrum(*axis) for axis in zip(shape, *(np.broadcast_to(v, (d,)) for v in
                                                                   (spacing, correlation_length, periodic)))]
        P = tuple(s.size for s in spectra)
        root = np.sqrt(reduce(np.multiply.outer, spectra))[..., :P[-1] // 2 + 1]    # rfftn half spectrum
        crop = (slice(None),) + tuple(slice(0, k) for k in shape)
        axes = tuple(range(1, d + 1))
        std = np.asarray(std, dtype=float)
        std = np.broadcast_to(std.ravel() if std.ndim > 1 else std, (n,))

        def apply(Z):
            W = Z.T.reshape((Z.shape[1],) + P)
            field = fft.irfftn(root * fft.rfftn(W, axes=axes), s=P, axes=axes)[crop]
            return field.reshape(Z.shape[1], n).T * std[:, None]

        return cls(apply, int(np.prod(P)), std ** 2)


def _perturb(state, E, variance, transform, log_center) -> np.ndarray:
    """Ensemble (n, M) from a state (n,) and perturbations E (n, M) of the analysis space."""
    if transform not in TRANSFORMS:
        raise ValueError(f'transform must be one of {TRANSFORMS} (got {transform!r})')
    if log_center not in LOG_CENTERS:
        raise ValueError(f'log_center must be one of {LOG_CENTERS} (got {log_center!r})')
    state = np.asarray(state, dtype=float).ravel()
    if E.shape[0] != state.size:                     # would broadcast silently
        raise ValueError(f'the sampler has {E.shape[0]} components, the state {state.size}')
    if transform == 'none':
        return state[:, None] + E
    if not np.all(state > 0):
        raise ValueError("transform='log' needs a positive state")
    shift = variance[:, None] / 2 if log_center == 'mean' else 0.0
    return state[:, None] * np.exp(E - shift)


def generate_ensemble(state, n_members, *, sampler, transform='none', log_center='median', rng=None) -> np.ndarray:
    """Ensemble (n, M) around one state (n,).

    transform='none': x_m = state + e_m, the sampler covariance in state units.
    transform='log' : x_m = state * exp(e_m) (log_center='median': state is the median of every
                      component) or state * exp(e_m - var/2) ('mean': state is the mean); the sampler
                      covariance is that of log x. E.g. std = ln(GSD), or log1p(cv^2) ** 0.5.
    Components with zero variance keep their exact value.
    """
    return _perturb(state, sampler.sample(n_members, rng=rng), sampler.variance, transform, log_center)


def ar1_step(previous, innovation, *, dt, tau) -> np.ndarray:
    """Exact step of a stationary AR(1) (Ornstein-Uhlenbeck) process over dt >= 0:
    a * previous + sqrt(1 - a^2) * innovation, a = exp(-dt / tau); the innovation has the stationary
    covariance. tau = inf keeps the previous value, tau = 0 gives an independent value."""
    x = np.inf if tau == 0 else dt / tau
    return np.exp(-x) * np.asarray(previous) + np.sqrt(-np.expm1(-2.0 * x)) * np.asarray(innovation)


def generate_trajectory(states, times, n_members, *, sampler, tau, transform='none', log_center='median',
                        rng=None) -> np.ndarray:
    """Ensembles (T, n, M) around deterministic states (T, n) at increasing times (T,).

    The perturbations of each member form an AR(1) process in time: cov(e(t_i), e(t_j)) =
    exp(-|t_i - t_j| / tau) B with B the sampler covariance, so the dates share one consistent
    ensemble (a statistical error model, not an ensemble of model integrations). Each date is then
    perturbed as in `generate_ensemble`.
    """
    rng = np.random.default_rng(rng)
    times = np.asarray(times, dtype=float)
    E = sampler.sample(n_members, rng=rng)
    out = [_perturb(states[0], E, sampler.variance, transform, log_center)]
    for k in range(1, times.size):
        E = ar1_step(E, sampler.sample(n_members, rng=rng), dt=times[k] - times[k - 1], tau=tau)
        out.append(_perturb(states[k], E, sampler.variance, transform, log_center))
    return np.stack(out)
