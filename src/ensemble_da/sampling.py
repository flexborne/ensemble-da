"""Gaussian perturbations that build an ensemble from one state, for models that cannot produce one.

The user states the error model explicitly: standard deviations, a covariance or its factor, a
Gaussian correlation over coordinates or over a regular grid, and an AR(1) correlation in time.
Every sampler draws E = A Xi with Xi ~ N(0, I), so E has covariance A A^T; nothing is fitted to
the sample afterwards. Forecast models stay outside the package.
"""
from __future__ import annotations

from math import ceil, log, prod, sqrt
from operator import index

import numpy as np
from scipy import fft
from scipy.linalg import toeplitz
from scipy.spatial.distance import cdist

from .covariance import check_symmetric
from .transform import check_transform

LOG_CENTERS = ('median', 'mean')
EPS = np.finfo(float).eps
DECAY = sqrt(-log(EPS))     # exp(-(d/L)^2) < machine epsilon beyond DECAY correlation lengths (about 6.0)
MAX_WORK_VALUES = 2 ** 26   # resource limit: white-noise values per block of members, and the default
                            # largest grid noise per member (512 MiB of float64; FFT peaks ~3x that)
DENSE_AXIS_POINTS = 1024    # open grid axes up to this length get a dense factor (its eigh takes < 1 s)


def _std(std, size=None) -> np.ndarray:
    """Standard deviations as an owned (size,) array: a scalar, (size,), or any array of size values (C order).
    Negative values would flip the sign of correlations silently."""
    s = np.asarray(std, dtype=float).ravel()
    s = np.array(np.broadcast_to(s, (s.size if size is None else size,)))
    if not np.all(s >= 0):
        raise ValueError('standard deviations must be non-negative')
    return s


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
    if not np.all(length > 0):                      # a negative length would pass silently through the square
        raise ValueError('correlation_length must be positive')
    s = _std(std, x.shape[0])
    return s[:, None] * np.exp(-cdist(x / length, x / length, 'sqeuclidean')) * s[None, :]


def _nonnegative(lam, size, what) -> np.ndarray:
    """Eigenvalues of a positive semi-definite matrix of dimension `size`, with rounding-level negative
    values set to zero. Accepted: size * eps * max(lam), the error bound of a symmetric eigensolver or a
    DFT of `size` terms (and of matrix entries assembled to machine precision); anything more negative
    means the matrix is not positive semi-definite."""
    if lam.size and lam.min() < -size * EPS * max(lam.max(), 0.0):
        raise ValueError(f'{what} is not positive semi-definite (eigenvalue {lam.min():.3g}, largest {lam.max():.3g})')
    return np.maximum(lam, 0.0)


def _covariance_factor(covariance) -> np.ndarray:
    """A with A A^T = B for a symmetric positive semi-definite B (eigendecomposition, so singular
    and zero matrices work)."""
    B = check_symmetric(covariance)
    w, V = np.linalg.eigh(B)
    return V * np.sqrt(_nonnegative(w, B.shape[0], 'covariance'))


def _dense_axis(n, periodic) -> bool:
    return not periodic and n <= DENSE_AXIS_POINTS


def _embedding_size(n, spacing, length, periodic) -> int:
    """White-noise points of one axis: n for a dense factor or a periodic axis (the circle itself), else the
    circulant embedding, P >= 2(n - 1) and far enough (DECAY lengths) that the kernel has vanished at the wrap."""
    if _dense_axis(n, periodic) or periodic:
        return n
    return fft.next_fast_len(2 * max(n - 1, ceil(DECAY * length / spacing)), real=True)


def _axis_operator(a, d, n, spacing, length, periodic, P):
    """C_a^(1/2) applied along axis a of an array (members, axis 1, ..., axis d): a dense factor of the
    axis correlation (exact, any correlation length), or a circulant square root by FFT (long or periodic
    axes; the embedding is cropped back to n points)."""
    if _dense_axis(n, periodic):
        w, V = np.linalg.eigh(toeplitz(np.exp(-((np.arange(n) * spacing / length) ** 2))))
        A = V * np.sqrt(_nonnegative(w, n, 'axis correlation'))
        return lambda F: np.moveaxis(np.tensordot(A, F, axes=([1], [a])), 0, a)
    half = np.sqrt(_axis_spectrum(n, spacing, length, periodic, P)).reshape((-1,) + (1,) * (d - a))
    crop = (slice(None),) * a + (slice(0, n),)
    return lambda F: fft.irfft(half * fft.rfft(F, axis=a), n=P, axis=a)[crop]


def _axis_spectrum(n, spacing, length, periodic, P) -> np.ndarray:
    """Eigenvalues 0..P//2 (the rest mirror them) of the symmetric circulant matrix whose leading n x n block
    is the unit-variance
    Gaussian correlation exp(-(d/L)^2) on n points of the axis (Dietrich & Newsam 1997); periodic axes
    use the periodized Gaussian of period n * spacing."""
    if n == 1:
        return np.ones(1)
    if periodic and length <= n * spacing:          # sum over a few images
        j = np.arange(n)
        images = ceil(DECAY * length / (n * spacing)) + 1
        row = sum(np.exp(-(((j + k * n) * spacing / length) ** 2)) for k in range(-images, images + 1))
        lam = fft.rfft(row / row[0]).real
    elif periodic:                                  # Poisson sum over a few frequencies k = q (mod n)
        m = 1 + ceil(DECAY * n * spacing / (np.pi * length))
        k = np.arange(-m, m + 1)
        lam = np.bincount(k % n, weights=np.exp(-((np.pi * length * k / (n * spacing)) ** 2)), minlength=n)
        lam = (lam * (n / lam.sum()))[:n // 2 + 1]
    else:
        j = np.arange(P)
        lam = fft.rfft(np.exp(-((np.minimum(j, P - j) * spacing / length) ** 2))).real
    return _nonnegative(lam, P, 'circulant embedding')


class GaussianSampler:
    """Zero-mean Gaussian perturbations E = A Xi, Xi ~ N(0, I), with covariance A A^T.

    Built once from the error model by one of the from_* constructors (the factor or the grid spectra
    are prepared there) and reused for every call of `sample`. __init__ is internal: it trusts that
    `variance` is the diagonal of what `apply` produces.
    """

    def __init__(self, apply, noise_size, variance):
        self._apply = apply                  # white noise (m, noise_size) -> perturbations (n, m)
        self._noise_size = noise_size
        self._variance = np.array(variance, dtype=float)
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
        step = max(1, MAX_WORK_VALUES // max(self._noise_size, 1))
        for start in range(0, n_members, step):
            stop = min(start + step, n_members)
            out[:, start:stop] = self._apply(rng.standard_normal((stop - start, self._noise_size)))
        return out

    @classmethod
    def from_std(cls, std, *, size=None) -> GaussianSampler:
        """Independent errors with standard deviations std (n,), or a scalar std for `size` components."""
        s = _std(std, size)
        return cls(lambda Z: s[:, None] * Z.T, s.size, s ** 2)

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
                  max_points=MAX_WORK_VALUES) -> GaussianSampler:
        """Gaussian correlation exp(-sum_a (d_a / L_a)^2) on a regular grid of any number of axes, sampled exactly
        axis by axis (C = C_1 x ... x C_d); the grid covariance is never formed. Open axes up to
        DENSE_AXIS_POINTS use a dense factor of the axis correlation, longer open axes a circulant embedding
        with FFTs, periodic axes (the periodized Gaussian) a circulant square root on the circle itself.

        spacing, correlation_length, periodic: scalars or one value per axis. std: a scalar, an array of the
        grid shape, or (n,) in C order. Samples are (n, M), n = prod(shape), in C order. The white noise per
        member (embeddings included) is sized before any allocation and must not exceed max_points.
        """
        shape = tuple(map(index, np.atleast_1d(shape)))
        d, n = len(shape), prod(shape)
        axes = list(zip(shape, *(np.broadcast_to(v, (d,)) for v in (spacing, correlation_length, periodic))))
        if not all(h > 0 and L > 0 for _, h, L, _ in axes):         # zero lengths would give NaN samples
            raise ValueError('spacing and correlation_length must be positive')
        sizes = [_embedding_size(*axis) for axis in axes]
        points = prod(sizes)
        if points > max_points:
            raise ValueError(f'the grid needs {points} white-noise points per member (max_points = {max_points}); '
                             'long axes with correlation lengths far beyond them inflate the circulant embedding')
        operators = [_axis_operator(a, d, *axis, P) for a, (axis, P) in enumerate(zip(axes, sizes), start=1)]
        s = _std(std, n)

        def apply(Z):
            F = Z.reshape((Z.shape[0], *sizes))
            for operator in operators:
                F = operator(F)
            return F.reshape(Z.shape[0], n).T * s[:, None]

        return cls(apply, points, s ** 2)


def _perturb(state, E, variance, transform, log_center) -> np.ndarray:
    """Ensemble (n, M) from a state (n,) and perturbations E (n, M) of the analysis space."""
    check_transform(transform)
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
    X = np.exp(np.log(state)[:, None] + E - shift)  # in log space: no overflow or underflow of exp(E - shift)
    np.copyto(X, state[:, None], where=(variance == 0)[:, None])    # unperturbed components keep their value
    return X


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
    covariance. dt = 0 or tau = inf keeps the previous value, tau = 0 (dt > 0) gives the innovation."""
    if not (dt >= 0 and tau >= 0):                  # also rejects NaN
        raise ValueError(f'dt and tau must be non-negative (got dt={dt}, tau={tau})')
    x = 0.0 if dt == 0 else (np.inf if tau == 0 else dt / tau)
    return np.exp(-x) * np.asarray(previous) + np.sqrt(-np.expm1(-2.0 * x)) * np.asarray(innovation)


def generate_trajectory(states, times, n_members, *, sampler, tau, transform='none', log_center='median',
                        rng=None) -> np.ndarray:
    """Ensembles (T, n, M) around deterministic states (T, n) at increasing times (T,).

    The perturbations of each member form an AR(1) process in time: cov(e(t_i), e(t_j)) =
    exp(-|t_i - t_j| / tau) B with B the sampler covariance, so the dates share one consistent
    ensemble (a statistical error model, not an ensemble of model integrations). Each date is then
    perturbed as in `generate_ensemble`.
    """
    states, times = np.asarray(states, dtype=float), np.asarray(times, dtype=float)
    if states.shape[0] != times.size:               # extra states would be ignored silently
        raise ValueError(f'{states.shape[0]} states for {times.size} times')
    if not (tau >= 0 and np.all(np.diff(times) > 0)):
        raise ValueError('tau must be non-negative and the times strictly increasing')
    rng = np.random.default_rng(rng)
    out = np.empty((times.size, sampler.size, n_members))
    E = sampler.sample(n_members, rng=rng)
    out[0] = _perturb(states[0], E, sampler.variance, transform, log_center)
    for k, dt in enumerate(np.diff(times), start=1):
        E = ar1_step(E, sampler.sample(n_members, rng=rng), dt=dt, tau=tau)
        out[k] = _perturb(states[k], E, sampler.variance, transform, log_center)
    return out
