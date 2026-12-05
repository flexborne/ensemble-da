"""Independent references shared by the tests and the experiments, written with NumPy only and sharing no
code with the package: Gaussian and periodized kernels, and the exact Gaussian posterior of a linear
trajectory (with the small model both use)."""
from __future__ import annotations

import numpy as np


def gaussian_kernel(points, length, std=1.0):
    """s_i s_j exp(-sum_a ((x_ia - x_ja) / L_a)^2) for (n, d) or (n,) points."""
    x = np.atleast_2d(np.asarray(points, dtype=float).T).T / np.asarray(length, dtype=float)
    s = np.broadcast_to(np.asarray(std, dtype=float), (len(x),))
    return s[:, None] * np.exp(-((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=-1)) * s[None, :]


def grid_points(shape, spacing=1.0):
    """(prod(shape), d) coordinates of a regular grid in C order."""
    axes = [np.arange(n) * h for n, h in zip(shape, np.broadcast_to(spacing, (len(shape),)))]
    return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, len(shape))


def periodic_kernel(n, spacing, length, images=400):
    """Periodized Gaussian on a circle of n points, by a long direct sum over images."""
    d = np.subtract.outer(np.arange(n), np.arange(n)) * spacing
    c = sum(np.exp(-(((d + k * n * spacing) / length) ** 2)) for k in range(-images, images + 1))
    return c / c[0, 0]


def exact_posteriors(transitions, noises, m0, P0, times, observations, lag):
    """The joint Gaussian of the trajectory x_k = A_k x_{k-1} + w_k, w_k ~ N(0, Q_k), conditioned for each
    time t on every observation up to t + lag. observations: {time: (values, indices, covariance)}.
    Returns {t: (mean, covariance, prior covariance)} of the state at t."""
    T, n = len(times), len(m0)
    mean, cov = np.zeros(T * n), np.zeros((T * n, T * n))
    mean[:n], cov[:n, :n] = m0, P0
    for k in range(1, T):
        b, p, A = slice(k * n, (k + 1) * n), slice((k - 1) * n, k * n), transitions[k - 1]
        mean[b] = A @ mean[p]
        cov[b, :k * n] = A @ cov[p, :k * n]
        cov[:k * n, b] = cov[b, :k * n].T
        cov[b, b] = A @ cov[p, p] @ A.T + noises[k - 1]
    out = {}
    for j, t in enumerate(times):
        used = [k for k, s in enumerate(times) if s in observations and s - t <= lag]
        rows = [k * n + i for k in used for i in observations[times[k]][1]]
        mu, P = mean, cov
        if rows:
            y = np.concatenate([observations[times[k]][0] for k in used])
            R = np.zeros((len(rows), len(rows)))
            start = 0
            for k in used:
                c = np.asarray(observations[times[k]][2], dtype=float)
                R[start:start + len(c), start:start + len(c)] = c
                start += len(c)
            K = np.linalg.solve(cov[np.ix_(rows, rows)] + R, cov[rows]).T
            mu, P = mean + K @ (y - mean[rows]), cov - K @ cov[rows]
        b = slice(j * n, (j + 1) * n)
        out[t] = mu[b], P[b, b], cov[b, b]
    return out


# A 2-component linear Gaussian model with process noise (tests/test_sequential.py, convergence.py)
LINEAR = {
    'times': [0.0, 0.3, 0.5, 1.0, 1.2],
    'A': np.array([[0.95, 0.3], [-0.1, 0.9]]),
    'Q': np.array([[0.05, 0.01], [0.01, 0.08]]),
    'm0': np.array([1.0, -0.5]),
    'P0': np.array([[1.0, 0.3], [0.3, 0.5]]),
    'observations': {0.0: ([0.8], [1], [[0.2]]), 0.3: ([1.3], [0], [[0.1]]),
                     1.0: ([0.4, 0.2], [0, 1], [[0.3, 0.05], [0.05, 0.2]]), 1.2: ([0.1], [1], [[0.1]])},
}


def linear_posteriors(lag):
    """exact_posteriors of the LINEAR model."""
    m = LINEAR
    steps = len(m['times']) - 1
    return exact_posteriors([m['A']] * steps, [m['Q']] * steps, m['m0'], m['P0'], m['times'], m['observations'], lag)
