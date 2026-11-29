"""Sequential filter and fixed-lag smoother: per-step equivalence with the joint analysis of the
buffered states, and convergence to the exact Gaussian posterior of a linear model."""
from __future__ import annotations

import numpy as np
import pytest

from ensemble_da import (Localization, Observations, analysis_update, assimilate, estimate_covariance,
                         perturbed_observations, run_cycle, run_sequential)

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
        for s in [s for s in buffer if t - s > lag + 1e-9]:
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
        assert np.allclose(out.filtered[t], filtered[t], rtol=0, atol=1e-12)
        assert np.allclose(out.smoothed[t], smoothed[t], rtol=0, atol=1e-12)


def test_lag_zero_is_the_sequence_of_assimilate_calls():
    out = run_sequential(forecast, initial(), TIMES, observations(), localization=LOC, rng=4)
    rng, obs, X = np.random.default_rng(4), observations(), initial()
    for k, t in enumerate(TIMES):
        if k:
            X = forecast(X, TIMES[k - 1], t)
        assert np.allclose(out.forecasts[t], X, rtol=0, atol=1e-13)          # same formula, other rounding
        o = obs.get(t, Observations.empty())
        X = assimilate(X, o.values, o.indices, o.covariance, localization=LOC, rng=rng).analysis
        assert np.allclose(out.filtered[t], X, rtol=0, atol=1e-13)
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


def _gaussian_posterior(mean, cov, rows, y, R):
    S = cov[np.ix_(rows, rows)] + R
    K = np.linalg.solve(S, cov[rows]).T
    return mean + K @ (y - mean[rows]), cov - K @ cov[rows]


def test_linear_gaussian_model_converges_to_the_exact_posterior():
    """Linear model with process noise; the reference conditions the exact joint Gaussian of the whole
    trajectory on the observations up to t + lag (independent of the package)."""
    times = np.array([0.0, 0.3, 0.5, 1.0, 1.2])
    A = np.array([[0.95, 0.3], [-0.1, 0.9]])
    Q = np.array([[0.05, 0.01], [0.01, 0.08]])
    m0, P0 = np.array([1.0, -0.5]), np.array([[1.0, 0.3], [0.3, 0.5]])
    obs = {0.0: Observations([0.8], [1], [[0.2]]), 0.3: Observations([1.3], [0], [[0.1]]),
           1.0: Observations([0.4, 0.2], [0, 1], [[0.3, 0.05], [0.05, 0.2]]), 1.2: Observations([0.1], [1], [[0.1]])}
    T, n, M = times.size, 2, 20_000

    mean = np.concatenate([np.linalg.matrix_power(A, k) @ m0 for k in range(T)])
    cov = np.zeros((T * n, T * n))
    cov[:n, :n] = P0
    for k in range(1, T):
        b, p = slice(k * n, (k + 1) * n), slice((k - 1) * n, k * n)
        cov[b, :k * n] = A @ cov[p, :k * n]
        cov[:k * n, b] = cov[b, :k * n].T
        cov[b, b] = A @ cov[p, p] @ A.T + Q
    rows = [(k, i) for k, t in enumerate(times) if t in obs for i in obs[t].indices]

    rng = np.random.default_rng(8)
    X0 = m0[:, None] + np.linalg.cholesky(P0) @ rng.standard_normal((n, M))
    LQ = np.linalg.cholesky(Q)
    noise = np.random.default_rng(9)

    def model(X, t0, t1):
        return A @ X + LQ @ noise.standard_normal(X.shape)

    for lag in (0.0, 0.25, np.inf):
        out = run_sequential(model, X0, times, obs, lag=lag, rng=10)
        for j, t in enumerate(times):
            seen = [r for r, (k, _) in enumerate(rows) if times[k] <= t + lag + 1e-9]
            idx = [rows[r][0] * n + rows[r][1] for r in seen]
            y = np.concatenate([obs[times[k]].values for k in sorted({rows[r][0] for r in seen})])
            R = np.zeros((len(seen), len(seen)))
            pos = 0
            for k in sorted({rows[r][0] for r in seen}):
                c = obs[times[k]].covariance
                R[pos:pos + len(c), pos:pos + len(c)] = c
                pos += len(c)
            mu, P = _gaussian_posterior(mean, cov, idx, y, R) if seen else (mean, cov)
            b = slice(j * n, (j + 1) * n)
            X = out.smoothed[t]
            assert np.all(np.abs(X.mean(axis=1) - mu[b]) < 6 * np.sqrt(np.diag(cov[b, b]) / M))
            assert np.linalg.norm(np.cov(X) - P[b, b]) < 0.05 * np.linalg.norm(P[b, b])


def test_log_transform_is_the_log_space_cycle():
    X0 = np.exp(initial())
    obs = {t: Observations(np.exp(o.values), o.indices, o.covariance) for t, o in observations().items()}
    out = run_sequential(lambda X, a, b: np.exp(F @ np.log(X)), X0, TIMES, obs, lag=0.4, transform='log', rng=11)
    ref = run_sequential(forecast, initial(), TIMES, observations(), lag=0.4, rng=11)
    for t in TIMES:
        assert np.allclose(np.log(out.smoothed[t]), ref.smoothed[t], rtol=0, atol=1e-12)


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
        assert np.allclose(out.filtered[t], old.analyses[t], rtol=0, atol=1e-13)
    assert TIMES[-1] not in old.analyses and TIMES[-1] in out.filtered
