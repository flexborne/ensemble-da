"""Gaussian perturbations that build an ensemble from one state, for models that cannot produce one.

The user states the error model explicitly: standard deviations, a covariance or its factor, a
Gaussian correlation over coordinates or over a regular grid, and an AR(1) correlation in time.
Every sampler draws E = A Xi with Xi ~ N(0, I), so E has covariance A A^T; nothing is fitted to
the sample afterwards. Forecast models stay outside the package.
"""
from __future__ import annotations

from math import ceil, log1p, log2, prod, sqrt
from operator import index

import numpy as np
from scipy import fft
from scipy.spatial.distance import cdist

from .covariance import check_symmetric
from .transform import check_transform, to_log

LOG_CENTERS = ('median', 'mean')
EPS = np.finfo(float).eps
DECAY = sqrt(log1p(2 / EPS))  # about 6.06: Gaussian tails beyond it sum below eps, 2 e^-D^2 / (1 - e^-D^2) = eps
MAX_WORK_VALUES = 2 ** 26   # limit of the white-noise array: values per block of members, and the default
                            # largest grid noise per member (512 MiB of float64); output and FFT temporaries
                            # come on top of it


def _std(std, size=None) -> np.ndarray:
    """Standard deviations as an owned (size,) array: a scalar, (size,), or any array of size values (C order).
    Negative values would flip the sign of correlations silently."""
    s = np.asarray(std, dtype=float).ravel()
    s = np.array(np.broadcast_to(s, (s.size if size is None else size,)))
    if not np.all(np.isfinite(s) & (s >= 0)):
        raise ValueError('standard deviations must be finite and non-negative')
    return s


def _gaussian_correlation(coordinates, correlation_length) -> np.ndarray:
    """C_ij = exp(-sum_a ((x_ia - x_ja) / L_a)^2) for (n, d) or (n,) coordinates."""
    x = np.asarray(coordinates, dtype=float)
    x, length = (x[:, None] if x.ndim == 1 else x), np.asarray(correlation_length, dtype=float)
    if length.size not in (1, x.shape[1]):          # would broadcast the coordinates silently
        raise ValueError(f'{length.size} correlation lengths for {x.shape[1]}-D coordinates')
    if not np.all(np.isfinite(length) & (length > 0)):     # a negative length would pass through the square
        raise ValueError('correlation_length must be finite and positive')
    return np.exp(-cdist(x / length, x / length, 'sqeuclidean'))


def gaussian_covariance(coordinates, *, std, correlation_length) -> np.ndarray:
    """B_ij = s_i s_j exp(-sum_a ((x_ia - x_ja) / L_a)^2) for (n, d) or (n,) coordinates.

    correlation_length: a scalar (isotropic) or one length per coordinate axis (anisotropic).
    The Gaussian kernel needs Euclidean coordinates; for [lat, lon] use a projection or 3-D
    Cartesian points on the sphere (chord distance).
    """
    C = _gaussian_correlation(coordinates, correlation_length)
    s = _std(std, C.shape[0])
    return s[:, None] * C * s[None, :]


def _correlation_factor(C) -> np.ndarray:
    """V sqrt(w) for a correlation matrix C = V diag(w) V^T (positive semi-definite, unit diagonal). Negative
    eigenvalues down to -n eps max(w) are the rounding of a symmetric eigensolver (and of entries assembled
    to machine precision) and become zero; anything more negative means C is not positive semi-definite."""
    w, V = np.linalg.eigh(C)
    if w.size and w[0] < -C.shape[0] * EPS * max(w[-1], 0.0):
        raise ValueError(f'covariance is not positive semi-definite (eigenvalue {w[0]:.3g} of its correlation, '
                         f'largest {w[-1]:.3g})')
    return V * np.sqrt(np.maximum(w, 0.0))


def _covariance_factor(covariance) -> np.ndarray:
    """A with A A^T = B for a symmetric positive semi-definite B, so singular and zero matrices work. The
    correlation D^-1 B D^-1, D = sqrt(diag B), is factorized and A = D V sqrt(w): the checks then do not
    depend on the units of the components."""
    B = check_symmetric(covariance)
    var = np.diag(B)
    if np.any(var < 0):
        raise ValueError('covariance has a negative variance')
    s = np.sqrt(var)
    if np.any(B[s == 0] != 0):
        raise ValueError('covariance is not positive semi-definite (a zero variance with non-zero covariances)')
    inv = np.divide(1.0, s, out=np.zeros_like(s), where=s > 0)
    return s[:, None] * _correlation_factor(B * np.outer(inv, inv))


def _periodic_spectrum(P, spacing, length) -> np.ndarray:
    """Eigenvalues 0..P//2 (the rest mirror them) of the unit-variance periodized Gaussian on P points of
    period P * spacing, summed directly (Poisson): w_q = sum_m exp(-(pi s (q/P + m))^2), s = L / spacing,
    normalized so the variance is 1 - non-negative by construction. For s <= 1/DECAY the correlations
    between distinct points sum below eps: the identity's spectrum."""
    s = length / spacing
    if P == 1 or s <= 1 / DECAY:
        return np.ones(P // 2 + 1)
    q, terms = fft.fftfreq(P), ceil(0.5 + DECAY / (np.pi * s))
    w = sum(np.exp(-((np.pi * s * (q + m)) ** 2)) for m in range(-terms, terms + 1))
    return (w * (P / w.sum()))[:P // 2 + 1]


def _leading_harmonics(P, lam):
    """(K, r): harmonics 0..K-1 carry all but at most eps * P of the spectrum's weight (so dropping the rest
    changes each covariance element by at most eps), and r real factor columns represent them."""
    weight = lam.copy()
    weight[1:(P + 1) // 2] *= 2                    # harmonics 0 < k < P/2 appear twice in the full spectrum
    tail = np.cumsum(weight[::-1])[::-1]           # tail[k]: weight of the harmonics k, k + 1, ...
    below = np.flatnonzero(tail <= EPS * P)
    K = int(below[0]) if below.size else lam.size
    return K, 1 + 2 * (min(K, (P + 1) // 2) - 1) + int(P % 2 == 0 and K > P // 2)


def _harmonics_factor(n, P, lam, K) -> np.ndarray:
    """The circulant square root evaluated at the n grid points from harmonics 0..K-1: columns
    sqrt(lam_0 / P), sqrt(2 lam_k / P) cos(2 pi k i / P), sqrt(2 lam_k / P) sin(2 pi k i / P) and the
    Nyquist term, so A A^T is the circulant covariance less the dropped harmonics."""
    k = np.arange(1, min(K, (P + 1) // 2))
    phase = 2 * np.pi * np.outer(np.arange(n), k) / P
    scale = np.sqrt(2 * lam[k] / P)
    columns = [np.full((n, 1), np.sqrt(lam[0] / P)), np.cos(phase) * scale, np.sin(phase) * scale]
    if P % 2 == 0 and K > P // 2:
        columns.append((np.sqrt(lam[P // 2] / P) * (-1.0) ** np.arange(n))[:, None])
    return np.hstack(columns)


def _axis_plan(n, spacing, length, periodic):
    """(white-noise points, factor or None) of one grid axis: the circulant square root of the periodized
    kernel, on the circle itself for a periodic axis, otherwise on P >= n - 1 + DECAY L/h points (the
    nearest image then lies DECAY correlation lengths from every pair of grid points, so each element is
    within eps of the open-axis kernel). It is applied by FFT, or as the equivalent factor of its leading
    harmonics when that takes fewer operations (n r <= P log2 P; long correlations concentrate the spectrum
    in a few harmonics)."""
    P = n if periodic else fft.next_fast_len(max(n, n - 1 + ceil(DECAY * length / spacing)), real=True)
    lam = _periodic_spectrum(P, spacing, length)
    K, r = _leading_harmonics(P, lam)
    if r < P and n * r <= P * log2(P):
        return r, _harmonics_factor(n, P, lam, K)
    return P, None


def _axis_operator(a, d, n, spacing, length, size, factor):
    """C_a^(1/2) applied along axis a of an array (members, axis 1, ..., axis d): the factor of the leading
    harmonics, or the circulant square root of the periodized kernel by FFT, cropped back to n points."""
    if factor is not None:
        return lambda F: np.moveaxis(np.tensordot(factor, F, axes=([1], [a])), 0, a)
    half = np.sqrt(_periodic_spectrum(size, spacing, length)).reshape((-1,) + (1,) * (d - a))
    crop = (slice(None),) * a + (slice(0, n),)
    return lambda F: fft.irfft(half * fft.rfft(F, axis=a), n=size, axis=a)[crop]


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
        """Gaussian correlation over scattered points (see `gaussian_covariance`), its correlation matrix
        factorized directly and scaled by std."""
        C = _gaussian_correlation(coordinates, correlation_length)
        return cls.from_factor(_std(std, C.shape[0])[:, None] * _correlation_factor(C))

    @classmethod
    def from_grid(cls, shape, *, std, spacing, correlation_length, periodic=False,
                  max_points=MAX_WORK_VALUES) -> GaussianSampler:
        """Gaussian correlation exp(-sum_a (d_a / L_a)^2) on a regular grid of any number of axes, sampled axis by
        axis (C = C_1 x ... x C_d) without forming the grid covariance; each axis reproduces its correlation to
        within eps per element (plus rounding). One spectral representation, positive semi-definite by
        construction: the circulant square root of the periodized kernel (periodic axes on the circle itself,
        open axes on an embedding), applied by FFT or, for spectra concentrated in few harmonics (long
        correlations), as the equivalent factor of those harmonics when that takes fewer operations.

        spacing, correlation_length, periodic: scalars or one value per axis. std: a scalar, an array of the
        grid shape, or (n,) in C order. Samples are (n, M), n = prod(shape), in C order. The white noise per
        member (embeddings included) is sized before any allocation and must not exceed max_points.
        """
        shape = tuple(map(index, np.atleast_1d(shape)))
        d, n = len(shape), prod(shape)
        axes = list(zip(shape, *(np.broadcast_to(v, (d,)) for v in (spacing, correlation_length, periodic))))
        if not all(np.isfinite(h) and np.isfinite(L) and h > 0 and L > 0 for _, h, L, _ in axes):
            raise ValueError('spacing and correlation_length must be finite and positive')
        plans = [_axis_plan(*axis) for axis in axes]
        sizes = [size for size, _ in plans]
        points = prod(sizes)
        if points > max_points:
            raise ValueError(f'the grid needs {points} white-noise points per member (max_points = {max_points})')
        operators = [_axis_operator(a, d, k, h, L, *plan)
                     for a, ((k, h, L, _), plan) in enumerate(zip(axes, plans), start=1)]
        s = _std(std, n)

        def apply(Z):
            F = Z.reshape((Z.shape[0], *sizes))
            for operator in operators:
                F = operator(F)
            return F.reshape(Z.shape[0], n).T * s[:, None]

        return cls(apply, points, s ** 2)


def _ensemble_maker(states, variance, transform, log_center):
    """Checks the generation settings once; returns make(k, E), the ensemble (n, M) of state k (of states
    (T, n)) perturbed by E (n, M) in the analysis space."""
    check_transform(transform)
    if log_center not in LOG_CENTERS:
        raise ValueError(f'log_center must be one of {LOG_CENTERS} (got {log_center!r})')
    states = np.asarray(states, dtype=float)
    if states.shape[1] != variance.size:             # would broadcast silently
        raise ValueError(f'the sampler has {variance.size} components, the state {states.shape[1]}')
    if transform == 'none':
        return lambda k, E: states[k][:, None] + E
    base = to_log(states) - (variance / 2 if log_center == 'mean' else 0.0)
    unperturbed = (variance == 0)[:, None]

    def make(k, E):
        X = np.exp(base[k][:, None] + E)             # in log space: no overflow or underflow of exp(E - shift)
        np.copyto(X, states[k][:, None], where=unperturbed)     # unperturbed components keep their value
        return X
    return make


def generate_ensemble(state, n_members, *, sampler, transform='none', log_center='median', rng=None) -> np.ndarray:
    """Ensemble (n, M) around one state (n,).

    transform='none': x_m = state + e_m, the sampler covariance in state units.
    transform='log' : x_m = state * exp(e_m) (log_center='median': state is the median of every
                      component) or state * exp(e_m - var/2) ('mean': state is the mean); the sampler
                      covariance is that of log x. E.g. std = ln(GSD), or log1p(cv^2) ** 0.5.
    Components with zero variance keep their exact value.
    """
    make = _ensemble_maker(np.ravel(state)[None, :], sampler.variance, transform, log_center)
    return make(0, sampler.sample(n_members, rng=rng))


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
    steps = np.diff(times)
    if states.shape[0] != times.size:               # extra states would be ignored silently
        raise ValueError(f'{states.shape[0]} states for {times.size} times')
    if not (tau >= 0 and np.all(steps > 0)):
        raise ValueError('tau must be non-negative and the times strictly increasing')
    make = _ensemble_maker(states, sampler.variance, transform, log_center)
    rng = np.random.default_rng(rng)
    out = np.empty((times.size, sampler.size, n_members))
    E = sampler.sample(n_members, rng=rng)
    out[0] = make(0, E)
    for k, dt in enumerate(steps, start=1):
        E = ar1_step(E, sampler.sample(n_members, rng=rng), dt=dt, tau=tau)
        out[k] = make(k, E)
    return out
