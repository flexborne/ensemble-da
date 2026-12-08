"""The analysis update: an ensemble Kalman step solved in observation space."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .observations import check_observation_covariance, check_operator, observation_ensemble


def apply_operator(H, X):
    """H X for an observation operator given as observed state indices (p,) or a (p, n) matrix."""
    H = np.asarray(H)
    return X[H] if H.ndim == 1 else H @ X


def analysis_update(B, H, Y, R, Xf):
    """Ensemble Kalman analysis computed in observation space.

    For every ensemble member m this minimizes
        J(x) = (x - xf_m)^T B^-1 (x - xf_m) + (H x - y_m)^T R^-1 (H x - y_m),
    whose minimizer is
        Xa = Xf + B H^T (H B H^T + R)^-1 (Y - H Xf),
    computed with one Cholesky factorization of the p x p innovation covariance. B may be
    singular (an unlocalized ensemble covariance); the increment then lies in the range of B.
    The relative accuracy of the increment is about machine epsilon times cond(H B H^T + R).

    B  : (n, n) background covariance, symmetric positive semi-definite.
    H  : (p,) integer indices of the observed state components, or a (p, n) matrix.
    Y  : (p, M) observations per member (perturbed if desired).
    R  : (p, p) observation-error covariance, symmetric positive definite.
    Xf : (n, M) forecast ensemble.  Returns Xa, (n, M).
    """
    B = np.asarray(B, dtype=float)
    Xf = np.asarray(Xf, dtype=float)
    Y = np.asarray(Y, dtype=float)
    Xf = Xf.reshape(-1, 1) if Xf.ndim == 1 else Xf
    Y = Y.reshape(-1, 1) if Y.ndim == 1 else Y
    n, p = Xf.shape[0], Y.shape[0]
    R = check_observation_covariance(R, p)
    H = check_operator(H, n, p)
    if H.ndim == 1:                                  # selection: observation k sees component H[k]
        BHt = B[:, H]
        S = B[np.ix_(H, H)] + R
    else:                                            # general linear observation operator
        BHt = B @ H.T
        S = H @ BHt + R
    return Xf + BHt @ solve_innovation(S, Y - apply_operator(H, Xf))


def solve_innovation(S, V) -> np.ndarray:
    """S^-1 V for the (p, p) innovation covariance S = H B H^T + R: one Cholesky factorization
    shared by every member (the columns of V)."""
    return cho_solve(cho_factor(S, lower=True), V)


def analysis_weights(C_yy, R, Yf, z, perturb, rng) -> np.ndarray:
    """Weights U = (C_yy + R)^-1 (Y - Yf) of the ensemble Kalman update X_a = X_f + C_xy U, shared by every
    analysis in observation space. C_yy: (p, p) covariance of the forecast observed values Yf (p, M);
    Y: the observations z perturbed per member (stochastic EnKF), or z repeated."""
    return solve_innovation(C_yy + R, observation_ensemble(z, R, Yf.shape[1], perturb, rng) - Yf)


def _rms(v) -> float:
    return float(np.sqrt(np.mean(v ** 2))) if v.size else float('nan')


def _spread(Z) -> float:
    return float(np.sqrt(np.mean(Z.var(axis=1, ddof=1))))


def diagnostics(Zf, Za, innovation, residual) -> dict:
    """Sizes, RMS of the innovation z - H mean(Zf) and of the residual z - H mean(Za), and the spreads of
    the forecast and analysis ensembles Zf, Za."""
    return {
        'n_state': int(Zf.shape[0]), 'n_obs': int(innovation.size), 'n_members': int(Zf.shape[1]),
        'innovation_rms': _rms(innovation), 'residual_rms': _rms(residual),
        'spread_forecast': _spread(Zf), 'spread_analysis': _spread(Za),
    }
