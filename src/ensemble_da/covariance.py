"""Ensemble covariance estimation and distance-based covariance localization."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

EARTH_RADIUS_M = 6_371_000.0
METRICS = ('euclidean', 'great_circle')


def anomalies(X) -> np.ndarray:
    """Ensemble deviations from the ensemble mean, X (n, M) -> (n, M)."""
    X = np.asarray(X, dtype=float)
    return X - X.mean(axis=1, keepdims=True)


def cross_covariance(A, D) -> np.ndarray:
    """Ensemble covariance (n, p) between anomalies A (n, M) and D (p, M), 1/(M-1) normalization."""
    return A @ D.T / (A.shape[1] - 1)


def estimate_covariance(X) -> np.ndarray:
    """Sample covariance of an ensemble X (n, M): rows are state components, 1/(M-1) normalization."""
    A = anomalies(X)
    return cross_covariance(A, A)


def check_symmetric(B, name='covariance') -> np.ndarray:
    """B as a float array, symmetrized; an asymmetric B would be read through one triangle silently.
    Accepted asymmetry: |B_ij - B_ji| <= n eps sqrt(|B_ii B_jj|), the rounding of the two entries relative to
    the scale of their components (so components in very different units are judged alike)."""
    B = np.asarray(B, dtype=float)
    if B.ndim != 2 or B.shape[0] != B.shape[1]:     # a (1, 2) array would broadcast to (2, 2) below
        raise ValueError(f'{name} must be a square matrix, got shape {B.shape}')
    if not np.all(np.isfinite(B)):                  # eigensolvers and Cholesky do not always report NaN
        raise ValueError(f'{name} must be finite')
    scale = np.sqrt(np.abs(np.diag(B)))
    if np.any(np.abs(B - B.T) > B.shape[0] * np.finfo(float).eps * np.outer(scale, scale)):
        raise ValueError(f'{name} must be symmetric')
    return 0.5 * B + 0.5 * B.T


def great_circle_distance(a, b) -> np.ndarray:
    """Pairwise great-circle distances in metres between (k, 2) and (l, 2) [lat, lon] arrays (degrees)."""
    a, b = np.radians(np.asarray(a, dtype=float)), np.radians(np.asarray(b, dtype=float))
    dlat = b[None, :, 0] - a[:, None, 0]
    dlon = b[None, :, 1] - a[:, None, 1]
    h = np.sin(dlat / 2) ** 2 + np.cos(a[:, None, 0]) * np.cos(b[None, :, 0]) * np.sin(dlon / 2) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


@dataclass(frozen=True, eq=False)
class Localization:
    """Distance-based localization factors for an ensemble covariance (Schur product B = rho * C).

        rho_ij = exp(-d_h(i, j) / L_h) * exp(-d_v(i, j) / L_v) * exp(-|t_i - t_j| / L_t)

    Coordinates are given once per state component (length n); a factor is applied only when both
    its coordinates and its radius are set. Components flagged in `decoupled` keep their variance
    but lose every covariance with other components (including themselves at other times).
    """

    horizontal: np.ndarray | None = None      # (n, d) positions; [lat, lon] degrees for great_circle
    vertical: np.ndarray | None = None        # (n,) vertical coordinate, e.g. depth
    horizontal_radius: float | None = None    # same unit as the horizontal distance (m for great_circle)
    vertical_radius: float | None = None
    time_radius: float | None = None          # used by multi-time (smoother) windows
    metric: str = 'euclidean'                 # 'euclidean' or 'great_circle'
    decoupled: np.ndarray | None = None       # (n,) bool

    def __post_init__(self):
        if self.metric not in METRICS:
            raise ValueError(f'metric must be one of {METRICS} (got {self.metric!r})')
        for name in ('horizontal_radius', 'vertical_radius', 'time_radius'):
            r = getattr(self, name)
            if r is not None and not (np.isfinite(r) and r > 0):
                raise ValueError(f'{name} must be a finite positive value (got {r})')
        if len({len(a) for a in (self.horizontal, self.vertical, self.decoupled) if a is not None}) > 1:
            raise ValueError('horizontal, vertical and decoupled need one entry per component each')

    def _size(self) -> int | None:
        for arr in (self.horizontal, self.vertical, self.decoupled):
            if arr is not None:
                return len(arr)
        return None

    def matrix(self, components=None, times=None) -> np.ndarray:
        """Localization matrix for the given state components (default: all of them), each
        optionally tagged with a time; repeated components at different times are allowed."""
        if components is None:
            n = self._size()
            if n is None:
                raise ValueError('pass components: no per-component coordinates to infer n from')
            components = np.arange(n)
        comp = np.asarray(components, dtype=int)
        return self.block(comp, comp, times, times, np.eye(comp.size, dtype=bool))   # decoupled: diagonal only

    def block(self, rows, cols, row_times=None, col_times=None, same=None) -> np.ndarray:
        """Localization factors between (component, time) rows and columns, (len(rows), len(cols)); the time
        factor applies when both time arrays are given. A decoupled component keeps factor 1 with the same
        element and 0 with every other; `same` marks the same elements, by default the same component at
        the same time."""
        r, c = np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)
        exponent = np.zeros((r.size, c.size))
        if self.horizontal is not None and self.horizontal_radius:
            pos = np.asarray(self.horizontal, dtype=float)
            a, b = pos[r].reshape(r.size, -1), pos[c].reshape(c.size, -1)
            dist = great_circle_distance(a, b) if self.metric == 'great_circle' else cdist(a, b)
            exponent += dist / self.horizontal_radius
        if self.vertical is not None and self.vertical_radius:
            z = np.asarray(self.vertical, dtype=float)
            exponent += np.abs(np.subtract.outer(z[r], z[c])) / self.vertical_radius
        timed = row_times is not None and col_times is not None
        if timed:
            dt = np.abs(np.subtract.outer(np.asarray(row_times, dtype=float), np.asarray(col_times, dtype=float)))
            if self.time_radius:
                exponent += dt / self.time_radius
        rho = np.exp(-exponent)
        if self.decoupled is not None:
            dec = np.asarray(self.decoupled, dtype=bool)
            if same is None:
                same = (r[:, None] == c[None, :]) & ((dt == 0) if timed else True)
            pair = dec[r][:, None] | dec[c][None, :]
            rho[pair] = same[pair]
        return rho


def check_localization(localization, n) -> None:
    """A Localization must have coordinates for exactly the n state components (rows 0..n-1 would read the
    coordinates of another state silently)."""
    size = localization._size() if isinstance(localization, Localization) else None
    if size not in (None, n):
        raise ValueError(f'the localization has coordinates for {size} components, the state has {n}')
