# Verification and benchmarks

Both scripts use seeded synthetic problems from [problems.py](problems.py): a smooth Gaussian
random-field ensemble on n components of [0, 1) (correlation length 0.05), p distinct observed
components, Gaussian observation errors, and localization `exp(-|x_i - x_j| / 0.1)`. A smoother
window holds K such states 0.5 apart, correlated across times (x_k = 0.8 x_(k−1) + 0.6 w_k), with
p observations per time (error variance 0.01 (k + 1) at time k) and temporal localization
`exp(-|t_i - t_j| / 1)`. Each records
its environment (Python, NumPy, SciPy, BLAS/LAPACK, CPU, OS, thread settings, git commit) through
[environment.py](environment.py).

## Independent numerical reference — `verify_reference.py`

Compares the production analysis (Cholesky factorization of the p × p innovation covariance) with
`reference_analysis`, an independent solver of the same minimization: weighted
least squares in state space, with B = S Sᵀ from an eigendecomposition and SVD least squares
(`numpy.linalg.lstsq`). The two share no code.

- **Filter grid** (gated), `analysis_update`: n ∈ {80, 160, 320, 640}, p ∈ {0.1 n, 0.2 n}, M ∈ {5, 12, 24, 48}, with
  and without localization, diagonal and correlated R, three seeds — 384 cases, 192 with a
  rank-deficient (unlocalized, M < n) ensemble covariance. Full analysis ensembles are compared by
  maximum absolute error, error relative to the analysis, and relative to the analysis increment;
  the script exits with code 1 if the worst relative increment error exceeds `--tol` (1e-9).
- **Smoother grid** (gated), `assimilate_window`: n ∈ {80, 160, 320}, K ∈ {2, 3} window times,
  p = 0.1 n per time, the same M, localization, R and seeds — 288 cases. The reference solves the
  full multi-time state of all K times (K n rows), so the check covers the observation-space window analysis, the
  temporal localization and the block-diagonal R as well as the solver.
- **Conditioning slice** (reported): unlocalized B with R = r I, r = 1e-2 … 1e-12. The relative
  error of the observation-space solution grows like machine epsilon × cond(H B Hᵀ + R).

```bash
python benchmarks/verify_reference.py          # -> results/verification.{json,csv}; --quick: one seed (CI)
```

## Timing — `benchmark_analysis.py`

Three solvers of the same analysis on identical inputs:

| Solver | Implementation | Dominant cost |
|---|---|---|
| `obs_cholesky` | `ensemble_da.analysis_update`: Cholesky of H B Hᵀ + R (observation space) | O(p³ + n p M) |
| `state_cholesky` | [baselines.py](baselines.py): information form in state space, n × n Cholesky | O(n³) |
| `state_lstsq` | `ensemble_da.reference_analysis`: state-space least squares (eigh + SVD) | O(n³), larger constant |

`state_cholesky` is the fair baseline for the speed-up of the observation-space formulation;
`state_lstsq` is the verification reference, timed for completeness. Both state-space solvers are
re-implementations of those formulations, not measurements of any other program.

Stages timed separately: covariance estimation, localization (factors and Schur product), solve
(per solver), and full analysis (covariance + localization + solve, per solver). Configurations
(n, p, M): (80, 8, 24), (160, 16, 24), (160, 32, 24), (320, 32, 24), (640, 64, 24), and an
ensemble-size sweep (320, 32, M) with M ∈ {12, 48, 96}; smoother windows (n, p per time, M, K):
(320, 32, 24, 2), (320, 32, 24, 3), (640, 64, 24, 3), with the solvers timed on their reduced window state
(`build_window_state`; a solver comparison — `assimilate_window` forms only the observation-space blocks).

Protocol: BLAS threads fixed through environment variables before NumPy is imported (default 1);
3 warm-up calls per stage; 30 samples per stage, interleaved across stages so drift affects all
of them alike; each sample averages as many calls as needed to last at least 5 ms (short stages
are not timed one call at a time); `time.perf_counter`, garbage collector off while timing. Each
stage reports median, quartiles, minimum and maximum, and the CPU/wall-time ratio (about 1 for a
single-threaded run). The maximum differences between the solvers' analyses are recorded.

```bash
python benchmarks/benchmark_analysis.py --threads 1 --repeats 30 --warmup 3   # -> results/benchmark.{json,csv}
```

Committed results in [results/](results/) were produced on the machine described in their
`environment` sections.

## Ensemble generation — `benchmark_sampling.py`

Times `GaussianSampler` preparation (eigendecomposition of a dense covariance, or the per-axis
factors and spectra of a grid) and one `sample` call of M members, separately, with the
peak traced memory of each (`tracemalloc`, NumPy allocations, output included). Configurations:
dense Gaussian covariances n ∈ {100, 1000, 2000} (M ∈ {20, 50, 100} at n = 1000), a rank-50 factor,
independent errors; grids (each axis applies the square root of the periodized kernel's spectrum by FFT
or, for long correlations, as the factor of its leading harmonics, whichever takes fewer operations): 1-D
100 000 (L = 50 steps), 2-D 256 × 256 open and periodic with L = 10, 2-D 2048 × 256, 3-D
64 × 64 × 32 (L = 4), 2-D 128 × 128 with L = 500 and 1000 steps (harmonics factors), and AR(1)
trajectories of T ∈ {8, 32, 100} dates on a 4096-point grid. Accuracy: the
relative Frobenius error of A Aᵀ against the target covariance for the dense models, and the sample
variance against the target for all (exact covariance reproduction of every sampler, including
extreme correlation lengths and periodic axes, is asserted in `tests/test_sampling.py`).

```bash
python benchmarks/benchmark_sampling.py        # -> results/sampling.{json,csv}
```

Same protocol as above (single BLAS thread by default, interleaved stages, samples of >= 5 ms),
with 10 samples per stage and 1 warm-up call. Both timing scripts share the command line, the thread
pinning and the measurement in [timing.py](timing.py).

## Convergence — `convergence.py`

Generation: for M independent Gaussian members with covariance B, E‖x̄ − μ‖² = tr B / M and, for the
unbiased sample covariance, E‖B̂ − B‖²_F = (‖B‖²_F + (tr B)²)/(M − 1). Over 200 repetitions per M ∈
{20, …, 1000} the mean of each error divided by its expectation is reported with a 95% interval for a grid
with FFT axes, a grid with leading-harmonics axes, scattered coordinates and an AR(1) trajectory (exact joint
space-time covariance). The interval assumes a roughly normal mean of the repetitions; the errors are
skewed chi-squares, so an occasional point outside it is expected (checked with 3000 repetitions where it
happened). Assimilation: the filter and the full smoother on a 2-component linear Gaussian model with
process noise, against the exact Kalman posteriors, M ∈ {20, …, 2000}; the errors of the ensemble mean and
covariance fall like 1/M (fitted log-log slopes are reported).

```bash
python benchmarks/convergence.py --plot        # -> results/convergence.{json,csv,png}
```

## Scenarios — `scenarios.py`

Paired comparisons on the twin experiment (`examples/demo_transport_1d.py`, 40 seeds; within a comparison
the truth, observations and random streams are identical): the forecast's velocity-error model against
the truth's AR(1) error (correct τ, white, too short, too long, constant), a constant error estimated as a
constant or as AR(1), 20 members with and without localization, and improved sampling (`oversample` 4)
against independent members (100 members; 20 with and without localization). Geometric means of the scored-RMSE
ratios with 95% intervals (t on the log ratios), seeds below 1, and spread / RMSE.

```bash
python benchmarks/scenarios.py --plot          # -> results/scenarios.{json,csv,png}
```
