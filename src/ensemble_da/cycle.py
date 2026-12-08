"""Model-independent sequential assimilation-forecast cycles.

The forecast model stays outside the package; a cycle receives a callable
    forecast(ensemble, t_from, t_to) -> ensemble.
run_sequential: the sequential filter and fixed-lag smoother, every observation group used once.
run_cycle: symmetric +/- window analyses (noda, filter, smoother); overlapping windows reuse
observations and the next forecast starts from the windowed analysis.
member_forecast: such a forecast from a model that advances one member, the members run in parallel.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from .analysis import analysis_weights, diagnostics
from .assimilate import assimilate_window
from .covariance import anomalies, check_localization, cross_covariance
from .observations import Observations, check_indices
from .transform import check_transform, to_space

MODES = ('noda', 'filter', 'smoother')


@dataclass(frozen=True)
class CycleStep:
    kind: str                     # 'analyze' | 'forecast'
    time: float                   # analyze: target time; forecast: destination time
    window: tuple = ()            # analyze: window times, the target last (length 1 = filter)
    source: float | None = None   # forecast: start time
    restart: str | None = None    # forecast: seeded from the 'analysis' or the 'forecast' at source


@dataclass
class CycleResult:
    steps: list = field(default_factory=list)       # executed step records, in order
    analyses: dict = field(default_factory=dict)    # time -> analysis ensemble (n, M)
    forecasts: dict = field(default_factory=dict)   # time -> latest forecast (times[0]: initial ensemble)


def member_forecast(step, workers=1):
    """forecast(ensemble, t_from, t_to) for run_sequential and run_cycle from a model of one member,
        step(member, state, t_from, t_to) -> state at t_to,
    member being the 0-based column and state (n,) its values. The members of one forecast run on `workers`
    threads: in parallel whenever the model releases the GIL, e.g. runs as a separate process."""
    def forecast(ensemble, t_from, t_to):
        X = np.asarray(ensemble, dtype=float)
        with ThreadPoolExecutor(workers) as pool:
            return np.column_stack(list(pool.map(lambda m: step(m, X[:, m], t_from, t_to), range(X.shape[1]))))
    return forecast


def _advance(forecast, start, t_from, t_to) -> np.ndarray:
    """The external forecast of a copy of `start` (its in-place changes cannot reach stored states)."""
    out = np.array(forecast(start.copy(), t_from, t_to), dtype=float)
    if out.shape != start.shape:
        raise ValueError(f'forecast returned shape {out.shape}, expected {start.shape}')
    return out


def _check_times(times, observations, minimum) -> list:
    times = [float(t) for t in times]
    if len(times) < minimum or not np.all(np.isfinite(times)) or any(b <= a for a, b in pairwise(times)):
        raise ValueError(f'times must be at least {minimum} finite, strictly increasing value(s)')
    unknown = set(observations) - set(times)
    if unknown:
        raise ValueError(f'observations given at times outside the cycle: {sorted(unknown)}')
    return times


def derive_windows(times, window):
    """0-based inclusive (first, last) indices of the times lying within +/- window of each time."""
    t = np.asarray(times, dtype=float)
    tol = 1e-9 + 16 * np.spacing(np.abs(t).max())     # the window cycle's allowance, kept for compatibility
    first = np.searchsorted(t, t - window - tol, side='left')
    last = np.searchsorted(t, t + window + tol, side='right') - 1
    return first.tolist(), last.tolist()


def plan_cycle(mode, times, window=0.0) -> list:
    """Deterministic analyze/forecast plan, built in one pass over the times.

    For every time but the last: analyse it (filter: that time alone; smoother: its +/- window),
    then forecast to the next time seeded from that analysis (noda: from the previous forecast).
    A smoother keeps forecasting to the end of the next window so its future states exist, and
    free-runs from the initial ensemble to the end of the first window before the first analysis.
    """
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES} (got {mode!r})')
    times = [float(t) for t in times]

    def chain(start, stop):                       # forecasts to times[start:stop], each from the previous one
        return [CycleStep('forecast', times[f], source=times[f - 1], restart='forecast') for f in range(start, stop)]

    if mode == 'noda':
        return chain(1, len(times))
    first, last = derive_windows(times, window) if mode == 'smoother' else (range(len(times)),) * 2
    steps = chain(1, last[0] + 1)
    for t in range(len(times) - 1):
        neighbours = times[first[t]:t] + times[t + 1:last[t] + 1]
        steps.append(CycleStep('analyze', times[t], window=tuple(neighbours + [times[t]])))
        steps.append(CycleStep('forecast', times[t + 1], source=times[t], restart='analysis'))
        steps += chain(t + 2, last[t + 1] + 1)
    return steps


def run_cycle(forecast, initial_ensemble, times, observations, *, mode='filter', window=0.0,
              localization=None, transform='none', perturb=True, rng=None) -> CycleResult:
    """Run a symmetric-window cycle with an external forecast model.

    Overlapping smoother windows reuse each observation in several analyses, and a forecast after a
    window analysis has already seen the observations of the time it reaches.

    forecast         : callable(ensemble (n, M), t_from, t_to) -> ensemble (n, M).
    initial_ensemble : (n, M) ensemble at times[0].
    times            : at least two strictly increasing times.
    observations     : {time: Observations}; a time without an entry has no observations.
    mode             : 'noda' (forecast only), 'filter', or 'smoother' (+/- window).
    localization     : optional Localization (per-component coordinates; time_radius for windows).
    rng              : Generator or seed; one generator serves the whole cycle.
    Every time but the last is analysed (filter/smoother); the last is forecast-only.
    """
    times = _check_times(times, observations, minimum=2)
    plan = plan_cycle(mode, times, window)
    rng = np.random.default_rng(rng)
    states = {times[0]: np.array(initial_ensemble, dtype=float)}   # stored states are always copies
    analyses, records = {}, []
    empty = Observations.empty()
    for step in plan:
        if step.kind == 'analyze':
            obs = [observations.get(t, empty) for t in step.window]
            res = assimilate_window([states[t] for t in step.window], obs, step.window,
                                    localization=localization, transform=transform, perturb=perturb, rng=rng)
            analyses[step.time] = res.analysis
            records.append({'step': 'analyze', 'time': step.time, 'window': step.window,
                            'diagnostics': res.diagnostics})
        else:
            start = analyses[step.source] if step.restart == 'analysis' else states[step.source]
            states[step.time] = _advance(forecast, start, step.source, step.time)
            records.append({'step': 'forecast', 'time': step.time, 'source': step.source, 'restart': step.restart})
    return CycleResult(steps=records, analyses=analyses, forecasts=states)


@dataclass
class SequentialResult:
    forecasts: dict = field(default_factory=dict)     # time -> forecast ensemble (times[0]: the initial one)
    filtered: dict = field(default_factory=dict)      # time -> analysis with the observations up to that time
    smoothed: dict = field(default_factory=dict)      # time -> analysis with the observations up to time + lag
    diagnostics: dict = field(default_factory=dict)   # time with observations -> diagnostics of its filter analysis


def run_sequential(forecast, initial_ensemble, times, observations, *, lag=0.0, localization=None,
                   transform='none', rng=None) -> SequentialResult:
    """Sequential ensemble Kalman filter (lag = 0) and fixed-lag smoother (lag > 0; inf: the whole past).

    Each observation group is assimilated once, at its time (Evensen & van Leeuwen 2000): with one set
    of perturbed observations y + N(0, R) and one Cholesky factorization it updates the current state
    and every earlier state within `lag` of it,
        X_i += (rho_i * C(X_i, H X_k)) (C(H X_k, H X_k) * rho_k + R)^-1 (Y - H X_k),
    C being ensemble covariances and rho the localization at the states' times. Each forecast starts
    from the filtered state; smoothed states are retrospective estimates and never seed a forecast.
    Every time is analysed, the first and the last included; one forecast per interval. A state at s is
    updated by the observations at t when t - s <= lag, compared as given in floating point (lag = 0 is
    the filter for any times; for decimal times give lag a margin, e.g. 0.3 + 1e-9).

    forecast     : callable(ensemble (n, M), t_from, t_to) -> ensemble (n, M).
    observations : {time: Observations}; a time without an entry has no observations. Errors at
                   different times are independent.
    localization : optional Localization; time_radius localizes the smoother's cross-time covariances.
    transform    : 'none', or 'log' for a positive state analysed as log-normal (encode mixed states
                   yourself and use 'none').
    """
    check_transform(transform)
    if not lag >= 0:                                  # NaN would never drop a state: a silent full smoother
        raise ValueError(f'lag must be >= 0 (got {lag})')
    times = _check_times(times, observations, minimum=1)
    check_localization(localization, np.shape(initial_ensemble)[0])
    from_space = np.exp if transform == 'log' else np.copy     # stored results never share memory
    rng = np.random.default_rng(rng)
    result = SequentialResult()
    buffer = {}                                       # time -> analysis-space state still within lag
    X = np.array(initial_ensemble, dtype=float)
    for k, t in enumerate(times):
        if k:
            X = _advance(forecast, result.filtered[times[k - 1]], times[k - 1], t)
        result.forecasts[t] = X
        while buffer and t - next(iter(buffer)) > lag:        # insertion order is time order
            oldest = next(iter(buffer))
            result.smoothed[oldest] = from_space(buffer.pop(oldest))
        buffer[t] = Zf = to_space(X, transform)
        obs = observations.get(t)
        if obs is not None and obs.values.size:
            idx, z, R = check_indices(obs.indices, Zf.shape[0]), to_space(obs.values, transform), obs.covariance
            A = anomalies(Zf)
            D = A[idx]
            C_now = _cross_covariance(A, t, D, idx, t, localization)
            U = analysis_weights(C_now[idx], R, Zf[idx], z, True, rng)
            buffer = {s: Z + (C_now if s == t else _cross_covariance(anomalies(Z), s, D, idx, t, localization)) @ U
                      for s, Z in buffer.items()}
            Za = buffer[t]
            result.diagnostics[t] = diagnostics(Zf, Za, z - Zf[idx].mean(axis=1), z - Za[idx].mean(axis=1))
            result.filtered[t] = from_space(Za)
        else:
            result.filtered[t] = X.copy()                 # not analysed: the forecast itself
    result.smoothed.update({s: from_space(Z) for s, Z in buffer.items()})
    return result


def _cross_covariance(A, time, D, obs_indices, obs_time, localization) -> np.ndarray:
    """Localized ensemble covariance (n, p) between a state with anomalies A (n, M) at `time` and the
    observed forecast anomalies D (p, M) at `obs_time`."""
    C = cross_covariance(A, D)
    if localization is None:
        return C
    n = A.shape[0]
    return C * localization.block(np.arange(n), obs_indices, np.full(n, time), np.full(len(obs_indices), obs_time))
