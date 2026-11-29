"""Sequential filter and fixed-lag smoother: per-step equivalence with the joint analysis of the
buffered states, and convergence to the exact Gaussian posterior of a linear model."""
from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest
from scipy.linalg import block_diag

from ensemble_da import (GaussianSampler, Localization, Observations, analysis_update, ar1_step, assimilate,
                         estimate_covariance, perturbed_observations, run_cycle, run_sequential)

N = 6
F = np.eye(N) * 0.9 + np.eye(N, k=1) * 0.2                    # a linear model, deterministic
TIMES = [0.0, 0.25, 0.4, 0.75, 1.0, 1.3]


def forecast(X, t0, t1):
    return F @ X


def observations():
    def obs(idx, values, var):
        return Observations(values, idx, np.diag(np.full(len(idx), var)))
    return {0.0: obs([1, 4], [0.5, -0.2], 0.1), 0.4: obs([0, 2, 5], [0.3, 0.1, 0.4], 0.05),
            0.75: Observations.empty(), 1.0: obs([3], [-0.4], 0.2), 1.3: obs([2, 3], [0.2, 0.0], 0.1)}


def initial(M=8, seed=1):
    return np.cumsum(np.random.default_rng(seed).standard_normal((N, M)), axis=0) / 2


LOC = Localization(horizontal=np.arange(N, dtype=float)[:, None], horizontal_radius=2.0, time_radius=0.5,
                   decoupled=np.array([False] * 5 + [True]))


def joint_reference(lag, localization, seed):
    """The same algorithm through the full-matrix path: at each observation time stack the buffered
    states, localize the joint covariance with Localization.matrix and call analysis_update."""
    rng = np.random.default_rng(seed)
    obs, buffer, filtered, smoothed = observations(), {}, {}, {}
    X = initial()
    for k, t in enumerate(TIMES):
        if k:
            X = forecast(filtered[TIMES[k - 1]], TIMES[k - 1], t)
        for s in [s for s in buffer if t - s > lag]:
            smoothed[s] = buffer.pop(s)
        buffer[t] = X
        o = obs.get(t)
        if o is not None and o.values.size:
            keys = list(buffer)
            stack = np.vstack([buffer[s] for s in keys])
            B = estimate_covariance(stack)
            if localization is not None:
                B = B * localization.matrix(np.tile(np.arange(N), len(keys)), np.repeat(keys, N))
            H = (len(keys) - 1) * N + o.indices                   # the current state is stacked last
            Y = perturbed_observations(o.values, o.covariance, X.shape[1], rng)
            parts = np.split(analysis_update(B, H, Y, o.covariance, stack), len(keys))
            buffer = dict(zip(keys, parts))
        filtered[t] = buffer[t]
    smoothed.update(buffer)
    return filtered, smoothed


@pytest.mark.parametrize('lag', [0.0, 0.4, np.inf])
@pytest.mark.parametrize('localization', [None, LOC], ids=['plain', 'localized'])
def test_blocks_match_the_joint_analysis(lag, localization):
    out = run_sequential(forecast, initial(), TIMES, observations(), lag=lag, localization=localization, rng=3)
    filtered, smoothed = joint_reference(lag, localization, 3)
    for t in TIMES:
        np.testing.assert_allclose(out.filtered[t], filtered[t], rtol=0, atol=1e-12)
        np.testing.assert_allclose(out.smoothed[t], smoothed[t], rtol=0, atol=1e-12)


def test_lag_zero_is_the_sequence_of_assimilate_calls():
    out = run_sequential(forecast, initial(), TIMES, observations(), localization=LOC, rng=4)
    rng, obs, X = np.random.default_rng(4), observations(), initial()
    for k, t in enumerate(TIMES):
        if k:
            X = forecast(X, TIMES[k - 1], t)
        np.testing.assert_allclose(out.forecasts[t], X, rtol=0, atol=1e-13)          # same formula, other rounding
        o = obs.get(t, Observations.empty())
        X = assimilate(X, o.values, o.indices, o.covariance, localization=LOC, rng=rng).analysis
        np.testing.assert_allclose(out.filtered[t], X, rtol=0, atol=1e-13)
        assert np.array_equal(out.smoothed[t], out.filtered[t])


def test_filtered_states_do_not_depend_on_the_lag():
    runs = [run_sequential(forecast, initial(), TIMES, observations(), lag=lag, rng=5) for lag in (0.0, 0.3, np.inf)]
    for t in TIMES:
        assert all(np.array_equal(r.filtered[t], runs[0].filtered[t]) for r in runs)
    assert np.array_equal(runs[2].smoothed[TIMES[-1]], runs[2].filtered[TIMES[-1]])
    assert not np.allclose(runs[2].smoothed[0.0], runs[2].filtered[0.0])       # later data reached t = 0


def test_one_observation_is_counted_once():
    """Constant scalar state, prior N(0, 1), one observation y = 1 with R = 1 among four dates: the
    posterior is N(0.5, 0.5) at every date (counting it twice would give variance 1/3)."""
    M = 100_000
    X0 = np.random.default_rng(6).standard_normal((1, M))
    obs = {1.0: Observations([1.0], [0], [[1.0]])}
    out = run_sequential(lambda X, a, b: X, X0, [0.0, 1.0, 2.0, 3.0], obs, lag=np.inf, rng=7)
    for t in (0.0, 1.0, 2.0, 3.0):
        assert abs(out.smoothed[t].var(ddof=1) - 0.5) < 0.02
        assert abs(out.smoothed[t].mean() - 0.5) < 0.02
    assert abs(out.filtered[0.0].var(ddof=1) - X0.var(ddof=1)) < 1e-12        # the filter at t = 0 saw nothing


def exact_posteriors(transitions, noises, m0, P0, times, obs, lag):
    """Exact Gaussian reference, independent of the package: the joint prior of the whole trajectory
    of x_k = A_k x_{k-1} + w_k, w_k ~ N(0, Q_k), conditioned for each time t on every observation up to
    t + lag. Returns {t: (mean, covariance)} of the state at t."""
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
        used = [k for k, s in enumerate(times) if s in obs and s - t <= lag]
        rows = [k * n + i for k in used for i in obs[times[k]].indices]
        mu, P = mean, cov
        if rows:
            y = np.concatenate([obs[times[k]].values for k in used])
            R = block_diag(*(obs[times[k]].covariance for k in used))
            K = np.linalg.solve(cov[np.ix_(rows, rows)] + R, cov[rows]).T
            mu, P = mean + K @ (y - mean[rows]), cov - K @ cov[rows]
        b = slice(j * n, (j + 1) * n)
        out[t] = mu[b], P[b, b], cov[b, b]
    return out


def assert_converged(X, mu, P, prior):
    M = X.shape[1]
    assert np.all(np.abs(X.mean(axis=1) - mu) < 6 * np.sqrt(np.diag(prior) / M))
    assert np.linalg.norm(np.cov(X) - P) < 0.05 * np.linalg.norm(P)


def test_linear_gaussian_model_converges_to_the_exact_posterior():
    times = [0.0, 0.3, 0.5, 1.0, 1.2]
    A = np.array([[0.95, 0.3], [-0.1, 0.9]])
    Q = np.array([[0.05, 0.01], [0.01, 0.08]])
    m0, P0 = np.array([1.0, -0.5]), np.array([[1.0, 0.3], [0.3, 0.5]])
    obs = {0.0: Observations([0.8], [1], [[0.2]]), 0.3: Observations([1.3], [0], [[0.1]]),
           1.0: Observations([0.4, 0.2], [0, 1], [[0.3, 0.05], [0.05, 0.2]]), 1.2: Observations([0.1], [1], [[0.1]])}
    M = 20_000
    X0 = m0[:, None] + np.linalg.cholesky(P0) @ np.random.default_rng(8).standard_normal((2, M))
    LQ = np.linalg.cholesky(Q)
    noise = np.random.default_rng(9)

    def model(X, t0, t1):
        return A @ X + LQ @ noise.standard_normal(X.shape)

    for lag in (0.0, 0.25, np.inf):
        out = run_sequential(model, X0, times, obs, lag=lag, rng=10)
        for t, (mu, P, prior) in exact_posteriors([A] * 4, [Q] * 4, m0, P0, times, obs, lag).items():
            assert_converged(out.smoothed[t], mu, P, prior)


def test_time_correlated_model_error_in_an_augmented_state():
    """z = [x, q, theta]: x_k = a x_{k-1} + b q_k + c theta + eta_k, with q an AR(1) model error
    (q_k = alpha_k q_{k-1} + beta_k w_k, alpha_k = exp(-dt_k / tau), w ~ N(0, s_q^2)) on non-uniform times
    and theta a constant parameter correlated with x. Only x is observed; the analysis must correct q and
    theta, and the forecast must carry the corrected q into ar1_step. Exact reference: Kalman conditioning
    of the augmented linear model, A_k = [[a, b alpha, c], [0, alpha, 0], [0, 0, 1]],
    Q_k = [[b^2 v + s_eta^2, b v, 0], [b v, v, 0], [0, 0, 0]], v = beta_k^2 s_q^2."""
    a, b, c, tau, s_q, s_eta = 0.9, 0.8, 0.5, 0.4, 0.6, 0.1
    times = [0.0, 0.2, 0.5, 0.6, 1.1, 1.4]
    m0, P0 = np.array([1.0, 0.0, 0.3]), np.array([[0.5, 0.0, 0.2], [0.0, s_q ** 2, 0.0], [0.2, 0.0, 0.3]])
    obs = {0.2: Observations([1.6], [0], [[0.05]]), 0.6: Observations([0.9], [0], [[0.05]]),
           1.1: Observations([1.4], [0], [[0.1]]), 1.4: Observations([1.1], [0], [[0.05]])}
    transitions, noises = [], []
    for t0, t1 in pairwise(times):
        alpha = np.exp(-(t1 - t0) / tau)
        v = (1 - alpha ** 2) * s_q ** 2
        transitions.append(np.array([[a, b * alpha, c], [0, alpha, 0], [0, 0, 1]]))
        noises.append(np.array([[b * b * v + s_eta ** 2, b * v, 0], [b * v, v, 0], [0, 0, 0]]))

    M = 40_000
    Z0 = m0[:, None] + np.linalg.cholesky(P0) @ np.random.default_rng(14).standard_normal((3, M))
    q_noise = GaussianSampler.from_std([s_q])
    noise = np.random.default_rng(15)

    def model(Z, t0, t1):
        x, q, theta = Z
        q = ar1_step(q, q_noise.sample(Z.shape[1], rng=noise)[0], dt=t1 - t0, tau=tau)
        return np.vstack([a * x + b * q + c * theta + s_eta * noise.standard_normal(x.size), q, theta])

    for lag in (0.0, np.inf):
        out = run_sequential(model, Z0, times, obs, lag=lag, rng=16)
        for t, (mu, P, prior) in exact_posteriors(transitions, noises, m0, P0, times, obs, lag).items():
            assert_converged(out.smoothed[t], mu, P, prior)
    late = out.smoothed[times[-1]]
    assert abs(late[2].mean() - m0[2]) > 0.05 and late[2].var() < 0.5 * P0[2, 2]    # theta learned


def test_log_transform_is_the_log_space_cycle():
    X0 = np.exp(initial())
    obs = {t: Observations(np.exp(o.values), o.indices, o.covariance) for t, o in observations().items()}
    out = run_sequential(lambda X, a, b: np.exp(F @ np.log(X)), X0, TIMES, obs, lag=0.4, transform='log', rng=11)
    ref = run_sequential(forecast, initial(), TIMES, observations(), lag=0.4, rng=11)
    for t in TIMES:
        np.testing.assert_allclose(np.log(out.smoothed[t]), ref.smoothed[t], rtol=0, atol=1e-12)


def test_noda_single_time_and_forecast_contract():
    calls = []

    def model(X, t0, t1):
        calls.append((t0, t1))
        X *= 2.0                                                  # in place: must not reach stored states
        return X

    out = run_sequential(model, np.ones((3, 4)), [0.0, 1.0, 2.0], {})
    assert calls == [(0.0, 1.0), (1.0, 2.0)] and out.diagnostics == {}
    assert np.array_equal(out.forecasts[0.0], np.ones((3, 4)))
    assert np.array_equal(out.forecasts[2.0], np.full((3, 4), 4.0))
    assert all(np.array_equal(out.filtered[t], out.forecasts[t]) for t in out.forecasts)

    one = run_sequential(model, initial(), [0.0], {0.0: observations()[0.0]}, rng=12)
    assert len(calls) == 2 and one.diagnostics[0.0]['n_obs'] == 2
    assert not np.allclose(one.filtered[0.0], initial())

    with pytest.raises(ValueError, match='shape'):
        run_sequential(lambda X, a, b: X[:2], initial(), [0.0, 1.0], {})
    with pytest.raises(ValueError, match='outside the cycle'):
        run_sequential(forecast, initial(), [0.0, 1.0], {0.5: observations()[0.0]})


def test_filter_reproduces_the_window_cycle_filter():
    """With the same random stream the lag-0 filter equals run_cycle('filter'), which does not analyse
    the last time."""
    out = run_sequential(forecast, initial(), TIMES, observations(), localization=LOC, rng=13)
    old = run_cycle(forecast, initial(), TIMES, observations(), mode='filter', localization=LOC, rng=13)
    for t in TIMES[:-1]:
        np.testing.assert_allclose(out.filtered[t], old.analyses[t], rtol=0, atol=1e-13)
    assert TIMES[-1] not in old.analyses and TIMES[-1] in out.filtered


def test_invalid_lag_and_indices_are_rejected():
    with pytest.raises(ValueError, match='lag'):
        run_sequential(forecast, initial(), TIMES, observations(), lag=float('nan'))
    with pytest.raises(ValueError, match='lag'):
        run_sequential(forecast, initial(), TIMES, observations(), lag=-0.1)
    with pytest.raises(ValueError, match='in 0..5'):                 # -1 would select the last component
        run_sequential(forecast, initial(), [0.0], {0.0: Observations([0.1], [-1], [[0.1]])})


def test_lag_zero_is_the_filter_for_times_one_ulp_apart():
    t = [1.0, float(np.nextafter(1.0, np.inf))]
    out = run_sequential(lambda X, a, b: X, initial(), t, {t[1]: Observations([0.3], [2], [[0.1]])}, lag=0.0, rng=17)
    np.testing.assert_array_equal(out.smoothed[t[0]], out.filtered[t[0]])
    np.testing.assert_array_equal(out.smoothed[t[0]], out.forecasts[t[0]])        # nothing reached t0



def test_one_member_cannot_be_analysed():
    with pytest.raises(ValueError, match='at least 2 members'):
        run_sequential(forecast, initial()[:, :1], TIMES, observations())
    assert run_sequential(forecast, initial()[:, :1], TIMES, {}).forecasts[TIMES[-1]].shape == (N, 1)   # free run
