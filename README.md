# ensemble-da

Model-independent ensemble Kalman analysis: filter and smoother with distance-based covariance
localization, for any forecast model — one that produces an ensemble, or one forecast plus a stated
error model from which the package generates the ensemble.

The package receives a forecast ensemble, observations, an observation operator and observation
errors, and returns the analysis ensemble with diagnostics. It does not implement a forecast
model; a sequential assimilation-forecast cycle takes the model as a function.

> Українська версія: [README.uk.md](README.uk.md)

---

## The analysis problem

For each ensemble member m the analysis minimizes

$$J(x) = (x - x^f_m)^\top B^{-1} (x - x^f_m) + (H x - y_m)^\top R^{-1} (H x - y_m),$$

whose minimizer is

$$X^a = X^f + B H^\top (H B H^\top + R)^{-1} (Y - H X^f).$$

- **Background covariance.** $B = \rho \circ C$, where $C$ is the sample covariance of the forecast
  ensemble $X^f$ (n × M) and $\rho$ the localization factors (Schur product). Without localization
  $B = C$ has rank at most M − 1; the update is still well defined: for a singular $B$ the
  minimization runs over $x^f_m + \mathrm{range}(B)$ with the pseudo-inverse $B^{+}$ in place of $B^{-1}$,
  and the formula above gives its minimizer (the increment lies in the range of $B$).
- **Solver.** One Cholesky factorization of the p × p matrix $H B H^\top + R$ (observation space)
  instead of an n × n system (state space): the factorization costs O(p³), not O(n³). For
  observations given as state indices only the blocks $B H^\top$ (n × p) and $H B H^\top$ are formed,
  from the ensemble anomalies and the localization factors of those pairs: O(n p M) time and O(n p)
  memory. A matrix $H$ forms $C$ and $\rho$: O(n²M) time and O(n²) memory. The relative accuracy of the increment is
  about machine epsilon × cond($H B H^\top + R$) — fine for localized covariances, degraded for an
  unlocalized $B$ with very small $R$ (see `benchmarks/verify_reference.py`).
- **Localization.** $\rho_{ij} = e^{-d_h(i,j)/L_h}\, e^{-d_v(i,j)/L_v}\, e^{-|t_i - t_j|/L_t}$ from
  per-component coordinates (Euclidean or great-circle horizontal distance, vertical distance, time).
  Selected components can be decoupled from all others.
- **Observation errors.** $R$ is any symmetric positive-definite matrix; the helper builds
  $R = \mathrm{diag}(\sigma_\text{meas}^2 + \sigma_\text{repr}^2)$ from separate measurement and
  representativeness errors.
- **Stochastic EnKF.** Each member assimilates $y_m = y + \varepsilon_m$, $\varepsilon_m \sim N(0, R)$
  (can be switched off: every member then assimilates $y$ itself, so the analysis spread lacks the
  $K R K^\top$ part; this is not a square-root filter).
- **Log-normal quantities.** With `transform='log'` positive states and observations are analysed
  as logarithms (R is then the covariance of $\ln y$, e.g. $\sigma = \ln \mathrm{GSD}$) and returned
  as positive values. A matrix $H$ then acts on $\ln x$ (a weighted geometric mean).
- **Smoother windows.** An analysis at time $t_K$ may use observations from neighbouring times
  $t_1 \dots t_K$. The analysis needs only the target ensemble at $t_K$ and the forecast values of
  every window observation: their cross-covariance and covariance (from the ensemble, with
  temporal localization) give exactly the analysis of the full multi-time state, which is never
  formed (`build_window_state` builds the equivalent reduced state for other uses). Windows take
  observed component indices (a selection operator). In the window cycle (`run_cycle`, mode `smoother`),
  overlapping windows use each observation in several analyses, while background and observation errors are treated as
  independent.

## Inputs and outputs

| | Object | Shape |
|---|---|---|
| in | forecast ensemble $X^f$ | (n, M), M ≥ 2 |
| in | observations $y$ | (p,) |
| in | observation operator $H$ | (p,) observed component indices, or a (p, n) matrix |
| in | observation-error covariance $R$ | (p, p) |
| in | localization $\rho$ (optional) | a `Localization` (per-component coordinates) or an (n, n) matrix |
| out | analysis ensemble $X^a$ | (n, M) — restart states for the next forecast |
| out | diagnostics | innovation and residual RMS, forecast and analysis spread, sizes |

## Install

```bash
pip install .                 # numpy and scipy only
pip install ".[test,plot]"    # + pytest, matplotlib for the example figure
pip install ".[bench]"        # + threadpoolctl, recorded by the benchmark
```

Python 3.11–3.13.

## Minimal example

```python
import numpy as np
from ensemble_da import assimilate, Localization, observation_covariance

rng = np.random.default_rng(0)
n, M = 100, 20
x = np.linspace(0, 1, n)
Xf = np.cumsum(rng.standard_normal((n, M)), axis=0) / 10      # forecast ensemble from any model
H = np.arange(0, n, 5)                                         # observed components
y = rng.standard_normal(H.size)                                # observations
R = observation_covariance(measurement_std=0.1, representativeness_std=0.05, n_obs=H.size)
loc = Localization(horizontal=x[:, None], horizontal_radius=0.1)

result = assimilate(Xf, y, H, R, localization=loc, rng=1)
result.analysis        # (n, M) analysis ensemble
result.diagnostics     # {'innovation_rms': ..., 'residual_rms': ..., ...}
```

## Sequential cycle with an external model

```python
from ensemble_da import Observations, run_sequential

def forecast(ensemble, t_from, t_to):          # your model: advance every member
    ...
    return ensemble_at_t_to

observations = {t: Observations(values, indices, R) for t, values in ...}
out = run_sequential(forecast, initial_ensemble, times, observations,
                     lag=0.25, localization=Localization(...), rng=1)
out.forecasts[t], out.filtered[t], out.smoothed[t], out.diagnostics[t]
```

`run_sequential` is the sequential filter (`lag=0`) and fixed-lag smoother (`lag > 0`, `inf` for
the whole past). Each observation group is assimilated once, at its time: it updates the current
state and every earlier state within `lag`, with one set of perturbed observations and one
Cholesky factorization. Forecasts always start from the filtered state, so `forecasts` are true
forecasts; `smoothed` states are retrospective estimates. No observations (`{}`) gives a free run.
A state at s is updated by the observations at t when t − s ≤ `lag`, compared as given in floating
point (`lag=0` is the filter for any times; give decimal lags a margin, e.g. `0.3 + 1e-9`).

`run_cycle` is the symmetric-window scheme: modes `noda`, `filter` and `smoother` (each time
analysed with the observations within ± `window`, the next forecast seeded from that analysis).
Overlapping windows reuse observations, and a forecast after a window analysis has already seen
the observations of the time it reaches; every time but the last is analysed. `plan_cycle` returns
its plan without running it.

A model that advances one member at a time, such as an external program run once per member,
becomes the forecast of either cycle with `member_forecast`; the members of each forecast run on
`workers` threads, in parallel whenever the model releases the GIL (a separate process does):

```python
from ensemble_da import member_forecast

def step(member, state, t_from, t_to):         # one member: its 0-based column and its state (n,)
    ...
    return state_at_t_to

out = run_sequential(member_forecast(step, workers=8), initial_ensemble, times, observations)
```

## Ensemble from one forecast

For a model that cannot produce an ensemble, the package builds one from an explicitly stated error
model; it never infers the error statistics from a single forecast.

```python
from ensemble_da import GaussianSampler, generate_ensemble, generate_trajectory

sampler = GaussianSampler.from_grid((ny, nx), std=0.35, spacing=(dy, dx), correlation_length=(5e3, 5e3))
Xf = generate_ensemble(forecast_state, 50, sampler=sampler, transform='log', rng=42)       # (n, 50)
X = generate_trajectory(forecast_states, times, 50, sampler=sampler, tau=0.5, transform='log', rng=42)
```

- **The generator** `GaussianSampler` draws, by default, independent members $E = A\,\Xi$,
  $\Xi \sim N(0, I)$, with covariance $A A^\top$; $A$ comes from `from_std` (independent), `from_covariance`
  (any symmetric positive semi-definite matrix), `from_factor` (low-rank or multivariate models),
  `from_coordinates` and `from_grid` (Gaussian correlation $\exp(-\sum_a (d_a/L_a)^2)$). A grid is
  sampled axis by axis ($C = C_1 \otimes \dots \otimes C_d$) by one
  spectral representation, positive semi-definite by construction: the square root of the periodized
  kernel's spectrum (periodic axes on the circle itself, open axes on an embedding of n − 1 + 6.06 L/h
  points), applied by FFT or — when long correlations concentrate the spectrum in a few harmonics — as
  the equivalent factor of those harmonics, whichever takes fewer operations. Each element of an axis
  correlation is within a few machine epsilons: the periodization (≤ ε on open axes), the dropped
  harmonics (≤ ε) and rounding. Nothing is fitted to the sample (the optional improved sampling below
  transforms a larger sample; `variance` stays the diagonal of the target covariance $A A^\top$).
- **Improved sampling** (Evensen 2004): `oversample=β` in `sample` and `generate_ensemble` draws βM
  independent members and gives their M − 1 leading singular modes to the M members by a uniformly random
  rotation with zero mean. The ensemble mean is then exact and the covariance carries less sampling noise;
  the members are exchangeable but no longer independent, so the contracts made for independent Gaussian
  members — `log_center='mean'`, the AR(1) dates of `generate_trajectory`, the convergence experiment —
  do not apply to it. Paired comparisons with independent members are in `benchmarks/scenarios.py`.
- **Log-normal states**: `transform='log'` gives $x_m = c\,e^{e_m}$ with $c$ the median, or
  $c\,e^{e_m - \sigma^2/2}$ with $c$ the mean (`log_center='mean'`); the covariance is that of $\log x$.
- **Dates**: `generate_trajectory` makes the perturbations an AR(1) process,
  $\mathrm{cov}(e(t_i), e(t_j)) = e^{-|t_i - t_j|/\tau} B$; `ar1_step` is the exact transition for
  model errors or parameters carried in an augmented state of the forecast.
- **Time-correlated model errors** belong in the analysed state: z = [x; q] with the forecast
  advancing q by `ar1_step` from its analysed value, so observations of x also correct q (see the
  twin experiment). A component without a position cannot be given factor 1 against a localized
  field (the localization matrix would be indefinite): analyse such states unlocalized, or supply
  coordinates for every component.
- Ensembles generated around fixed fields describe a prior error model, not model dynamics. Correlation
  lengths of the error model and localization radii are independent settings.

## Command line

```bash
ensemble-da assimilate case.npz -o result [--transform log] [--no-perturb] [--seed 1]
ensemble-da assimilate-window window.npz -o result [--transform log] [--no-perturb] [--seed 1]
ensemble-da sample prior.npz -o ensemble --members 50 [--transform log] [--log-center mean] [--oversample 4] [--seed 42]
ensemble-da sample-trajectory prior_times.npz -o trajectory --members 50 --tau 0.5 [--seed 42]
```

- `assimilate`: `forecast`, `observations`, `observation_covariance`, `observation_indices` (or
  `observation_operator`) and optionally `localization`.
- `assimilate-window`: `forecasts` (T, n, M), `times`, `target_index`, `observations` and
  `observation_indices` of all times with `offsets` (T + 1), `covariance_blocks` (the per-time R
  blocks flattened in C order), optionally the `Localization` fields (`horizontal`, `vertical`,
  `horizontal_radius`, `vertical_radius`, `time_radius`, `metric`, `decoupled`).
- `sample`: `state` (n,); `sample-trajectory`: `states` (T, n) and `times`. Exactly one error model:
  `std`; `covariance`; `factor`; `coordinates` + `std` + `correlation_length`; or `shape` + `spacing` +
  `std` + `correlation_length` (+ `periodic`). `sample` writes `forecast`, ready for `assimilate`.

Each command writes `<output>.npz` and `<output>.json` (diagnostics, or the generation settings
with the seed; without `--seed` the drawn entropy is recorded; non-finite numbers are written as the
strings `"nan"`, `"inf"`, `"-inf"`). `target_index` follows Python indexing (`-1` is the last time). The sequential cycle needs a forecast
model and stays in the Python API.

## Reproducing the experiments

```bash
pytest -q                                      # test suite, no external data
python examples/demo_transport_1d.py --seeds 40 --plot demo.png
python benchmarks/verify_reference.py          # comparison with an independent solver
python benchmarks/benchmark_analysis.py        # timing; see benchmarks/README.md
python benchmarks/benchmark_sampling.py        # ensemble generation: time, memory, accuracy
python benchmarks/convergence.py --plot        # statistical convergence against exact references
python benchmarks/scenarios.py --plot          # paired scenario comparisons on the twin experiment
```

- **Twin experiment** ([examples/demo_transport_1d.py](examples/demo_transport_1d.py)), the whole
  cycle: a log-normal prior with a Gaussian correlation on a periodic grid (`GaussianSampler`)
  gives the truth and a generated ensemble (200 cells, 100 members); a periodic 1-D
  advection-diffusion model forecasts it with a time-correlated (AR(1)) velocity error carried in an
  augmented state; 50 log-normal observations per time are assimilated by `run_sequential` as a
  filter and a fixed-lag smoother. It reports the errors against the truth of true forecasts,
  filtered states and smoothed (retrospective) states, and of the estimated velocity error;
  `--seeds N` summarizes the ratios over N seeds. The toy model lives in `examples/`, outside the
  package. The earlier symmetric-window experiment is commit `123e762`.
- **Independent reference** ([benchmarks/verify_reference.py](benchmarks/verify_reference.py)):
  the production solver against state-space weighted least squares on 384 filter problems and 288
  smoother windows (the observation-space window analysis against the full multi-time state), including
  rank-deficient ensemble covariances (fails above a tolerance), plus a conditioning slice.
- **Benchmarks** ([benchmarks/benchmark_analysis.py](benchmarks/benchmark_analysis.py)): stage
  timings of the observation-space solver against two state-space solvers of the same problem
  (Cholesky and least squares), for filter steps and smoother windows, with the environment
  recorded; [benchmarks/benchmark_sampling.py](benchmarks/benchmark_sampling.py) times ensemble
  generation (dense factors, FFT grids, trajectories) with peak memory and accuracy; raw results in
  [benchmarks/results/](benchmarks/results/).
- **Convergence** ([benchmarks/convergence.py](benchmarks/convergence.py)): generated ensembles against
  the exact expectations E‖x̄ − μ‖² = tr B / M and E‖B̂ − B‖²_F = (‖B‖²_F + (tr B)²)/(M − 1) in four
  cases of the generator — grid axes by FFT, grid axes by the harmonics factor, scattered coordinates,
  AR(1) trajectory (ratio ≈ 1; an occasional point outside its 95% interval is expected), and the filter and
  smoother on a linear Gaussian model against the exact posteriors (errors fall like 1/M; fitted
  log-log slopes about −1). The conditional analysis covariance for a fixed forecast,
  E[cov X^a | X^f] = (I − KH) B (I − KH)ᵀ + K R Kᵀ, is a test (`tests/test_assimilate.py`).
- **Scenarios** ([benchmarks/scenarios.py](benchmarks/scenarios.py)): paired comparisons over 40 seeds
  on the twin experiment, with 95% intervals of the geometric-mean ratios and spread / RMSE: the
  velocity error's correlation time modelled correctly, as white, too short, too long or constant;
  a constant error estimated as a constant or as AR(1); localization with 20 members; improved sampling
  (`oversample` 4) against independent members, with 100 members and with 20 with and without localization.

## Package layout

| Module | Contents |
|---|---|
| `assimilate.py` | `assimilate`, `assimilate_window`, `AssimilationResult` — the public analysis step, with the optional log transform |
| `analysis.py` | `analysis_update` — observation-space Kalman update (Cholesky) |
| `covariance.py` | `estimate_covariance`, `Localization`, `great_circle_distance` |
| `observations.py` | `observation_covariance`, `perturbed_observations`, `Observations` |
| `state.py` | `build_window_state` — reduced multi-time state of a smoother window |
| `cycle.py` | `run_sequential`, `run_cycle`, `plan_cycle` — sequential cycles with an injected forecast function; `member_forecast` — that function from a model of one member, the members in parallel |
| `sampling.py` | `GaussianSampler`, `generate_ensemble`, `generate_trajectory`, `ar1_step`, `gaussian_covariance` |
| `transform.py` | `to_space`, `to_log` — the analysis space: the state as given or its log |
| `reference.py` | `reference_analysis` — independent state-space solver for verification |
| `cli.py` | `ensemble-da assimilate`, `assimilate-window`, `sample`, `sample-trajectory` |

## Reference

The package implements, independently of the forecast model, the analysis method of

Kovalets I. V., Bezhenar R., Maderich V., Shrubkovsky O. (2026). Data assimilation for the POSEIDON-R
compartment model applied to the reconstruction of ¹³⁷Cs in the Black Sea following the Chornobyl
accident. *Computational Geosciences* 30(4), 74. https://doi.org/10.1007/s10596-026-10476-9

The sequential cycle and the ensemble generation follow the methods of

- Perturbed observations (stochastic EnKF):
  Burgers G., van Leeuwen P. J., Evensen G. (1998). Analysis scheme in the ensemble Kalman filter.
  *Monthly Weather Review* 126(6), 1719–1724. https://doi.org/10.1175/1520-0493(1998)126%3C1719:ASITEK%3E2.0.CO;2
- The ensemble Kalman smoother (`run_sequential` with `lag > 0`):
  Evensen G., van Leeuwen P. J. (2000). An ensemble Kalman smoother for nonlinear dynamics.
  *Monthly Weather Review* 128(6), 1852–1867. https://doi.org/10.1175/1520-0493(2000)128%3C1852:AEKSFN%3E2.0.CO;2
- Spectral pseudo-random fields for ensembles, AR(1) model errors, the augmented state:
  Evensen G. (2003). The Ensemble Kalman Filter: theoretical formulation and practical implementation.
  *Ocean Dynamics* 53(4), 343–367. https://doi.org/10.1007/s10236-003-0036-9
- Improved sampling (`oversample`):
  Evensen G. (2004). Sampling strategies and square root analysis schemes for the EnKF.
  *Ocean Dynamics* 54(6), 539–560. https://doi.org/10.1007/s10236-004-0099-2
- Circulant embedding (`GaussianSampler.from_grid`):
  Dietrich C. R., Newsam G. N. (1997). Fast and exact simulation of stationary Gaussian processes through
  circulant embedding of the covariance matrix. *SIAM Journal on Scientific Computing* 18(4), 1088–1107.
  https://doi.org/10.1137/S1064827592240555

## License

MIT — see [LICENSE](LICENSE). Citation metadata: [CITATION.cff](CITATION.cff).
