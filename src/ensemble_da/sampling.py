"""Gaussian perturbations that build an ensemble from one state, for models that cannot produce one.

The user states the error model explicitly: standard deviations, a covariance or its factor, a
Gaussian correlation over coordinates or over a regular grid, and an AR(1) correlation in time.
Every sampler draws E = A Xi with Xi ~ N(0, I), so E has covariance A A^T; nothing is fitted to
the sample afterwards. Forecast models stay outside the package.
"""
from __future__ import annotations

import numpy as np
from scipy import fft
from scipy.spatial.distance import cdist

from .assimilate import TRANSFORMS

LOG_CENTERS = ('median', 'mean')
DECAY = 6.1            # exp(-(d/L)^2) < 1e-16 beyond 6.1 correlation lengths
TOLERANCE = 1e-10      # relative asymmetry or negative eigenvalue accepted as rounding
MAX_POINTS = 2 ** 26   # default limit of the embedded grid per member (~1.5 GiB peak work in the FFTs)
CHUNK = 2 ** 24        # white-noise values drawn and transformed per block of members


def gaussian_covariance(coordinates, *, std, correlation_length) -> np.ndarray:
    """B_ij = s_i s_j exp(-sum_a ((x_ia - x_ja) / L_a)^2) for (n, d) or (n,) coordinates.

    correlation_length: a scalar (isotropic) or one length per coordinate axis (anisotropic).
    The Gaussian kernel needs Euclidean coordinates; for [lat, lon] use a projection or 3-D
    Cartesian points on the sphere (chord distance).
    """
    x = np.asarray(coordinates, dtype=float)
    x, length = (x[:, None] if x.ndim == 1 else x), np.asarray(correlation_length, dtype=float)
    if length.size not in (1, x.shape[1]):          # would broadcast the coordinates silently
        raise ValueError(f'{length.size} correlation lengths for {x.shape[1]}-D coordinates')
    x = x / length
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


def _embedding_size(n, spacing, length, periodic) -> int:
    """Points of the circulant embedding of one axis: the circle itself for a periodic axis, otherwise
    P >= 2(n - 1), and far enough (6.1 L) that the kernel has decayed at the wrap."""
    if n == 1 or periodic:
        return n
    return fft.next_fast_len(2 * max(n - 1, int(np.ceil(DECAY * length / spacing))))


def _axis_spectrum(n, spacing, length, periodic, P) -> np.ndarray:
    """Eigenvalues (P,) of the symmetric circulant matrix whose leading n x n block is the unit-variance
    Gaussian correlation exp(-(d/L)^2) on n points of the axis (Dietrich & Newsam 1997); periodic axes
    use the periodized Gaussian of period n * spacing. Only rounding-level negative values are accepted."""
    if n == 1:
        return np.ones(1)
    if periodic and length <= n * spacing:          # sum over a few images
        j = np.arange(n)
        images = int(np.ceil(DECAY * length / (n * spacing))) + 1
        row = sum(np.exp(-(((j + k * n) * spacing / length) ** 2)) for k in range(-images, images + 1))
        lam = fft.fft(row / row[0]).real
    elif periodic:                                  # Poisson sum over a few frequencies k = q (mod n)
        k = np.arange(-1 - int(np.ceil(DECAY * n * spacing / (np.pi * length))), 0)
        k = np.concatenate([k, [0], -k[::-1]])
        lam = np.zeros(n)
        np.add.at(lam, k % n, np.exp(-((np.pi * length * k / (n * spacing)) ** 2)))
        lam *= n / lam.sum()
    else:
        j = np.arange(P)
        lam = fft.fft(np.exp(-((np.minimum(j, P - j) * spacing / length) ** 2))).real
    if lam.min() < -TOLERANCE * lam.max():
        raise ValueError(f'circulant embedding is not positive semi-definite (eigenvalue {lam.min() / lam.max():.3g} '
                         'of the largest)')
    return np.maximum(lam, 0.0)


class GaussianSampler:
    """Zero-mean Gaussian perturbations E = A Xi, Xi ~ N(0, I), with covariance A A^T.

    Built once from the error model (the factor or the grid spectra are prepared here) and reused
    for every call of `sample`.
    """

    def __init__(self, apply, noise_size, variance):
        self._apply = apply                  # white noise (m, noise_size) -> perturbations (n, m)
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
        """Perturbations (n, M); rng is a Generator or a seed. Members are drawn in blocks that bound
        the work memory; each member takes consecutive noise values, so blocks change results only by
        rounding."""
        rng = np.random.default_rng(rng)
        out = np.empty((self.size, n_members))
        step = max(1, CHUNK // max(self._noise_size, 1))
        for start in range(0, n_members, step):
            stop = min(start + step, n_members)
            out[:, start:stop] = self._apply(rng.standard_normal((stop - start, self._noise_size)))
        return out

    @classmethod
    def from_std(cls, std, *, size=None) -> GaussianSampler:
        """Independent errors with standard deviations std (n,), or a scalar std for `size` components."""
        std = np.asarray(std, dtype=float)
        std = std.ravel() if size is None else np.broadcast_to(std, (size,))
        return cls(lambda Z: std[:, None] * Z.T, std.size, std ** 2)

    @classmethod
    def from_factor(cls, factor) -> GaussianSampler:
        """Covariance A A^T given by a factor A (n, r): low-rank, multivariate or non-stationary models."""
        A = np.array(factor, dtype=float)
        return cls(lambda Z: A @ Z.T, A.shape[1], np.einsum('ij,ij->i', A, A))

    @classmethod
    def from_covariance(cls, covariance) -> GaussianSampler:
        """A symmetric positive semi-definite covariance (n, n)."""
        return cls.from_factor(_covariance_factor(covariance))

    @classmethod
    def from_coordinates(cls, coordinates, *, std, correlation_length) -> GaussianSampler:
        """Gaussian correlation over scattered points; see `gaussian_covariance`."""
        return cls.from_covariance(gaussian_covariance(coordinates, std=std, correlation_length=correlation_length))

    @classmethod
    def from_grid(cls, shape, *, std, spacing, correlation_length, periodic=False,
                  max_points=MAX_POINTS) -> GaussianSampler:
        """Gaussian correlation exp(-sum_a (d_a / L_a)^2) on a regular grid of 1-3 axes, sampled exactly by
        circulant embedding with FFTs, one axis after another; the grid covariance is never formed.

        spacing, correlation_length, periodic: scalars or one value per axis (periodic axes use the
        periodized Gaussian). std: a scalar, an array of the grid shape, or (n,) in C order. Samples are
        (n, M), n = prod(shape), in C order. The embedding is sized before any allocation and must not
        exceed max_points per member (correlation lengths far beyond the grid need from_covariance).
        """
        shape = tuple(int(s) for s in np.atleast_1d(shape))
        d, n = len(shape), int(np.prod(shape))
        axes = list(zip(shape, *(np.broadcast_to(v, (d,)) for v in (spacing, correlation_length, periodic))))
        if not all(h > 0 and L > 0 for _, h, L, _ in axes):         # zero lengths would give NaN samples
            raise ValueError('spacing and correlation_length must be positive')
        sizes = [_embedding_size(*axis) for axis in axes]
        points = float(np.prod(sizes, dtype=float))
        if points > max_points:
            raise ValueError(f'the circulant embedding needs {points:.3g} points per member (max_points = '
                             f'{max_points}); use from_covariance for correlation lengths far beyond the grid')
        halves = [np.sqrt(_axis_spectrum(*axis, P))[:P // 2 + 1].reshape((-1,) + (1,) * (d - a))
                  for a, (axis, P) in enumerate(zip(axes, sizes), start=1)]
        std = np.asarray(std, dtype=float)
        std = np.broadcast_to(std.ravel() if std.ndim > 1 else std, (n,))

        def apply(Z):
            F = Z.reshape((Z.shape[0],) + tuple(sizes))
            for a, (k, P, half) in enumerate(zip(shape, sizes, halves), start=1):   # C_a^(1/2) along axis a
                F = fft.irfft(half * fft.rfft(F, axis=a), n=P, axis=a)[(slice(None),) * a + (slice(0, k),)]
            return F.reshape(Z.shape[0], n).T * std[:, None]

        return cls(apply, int(points), std ** 2)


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
