"""Statistical convergence against exact references as the ensemble grows.

Generation: M independent Gaussian members with covariance B satisfy E||mean - mu||^2 = tr(B) / M and,
for the unbiased sample covariance, E||B_hat - B||_F^2 = (||B||_F^2 + tr(B)^2) / (M - 1). For each sampler
the script reports the mean error over the repetitions divided by that expectation, with a 95% interval
(about 1 when the sampler has the stated covariance): grid axes by FFT, grid axes by the leading-harmonics factor,
scattered coordinates, and an AR(1) trajectory (its joint space-time covariance). The interval assumes a
roughly normal mean over the repetitions; for a nearly rank-one B the error is a skewed chi-square with few
degrees of freedom and needs many more repetitions.

Assimilation: a linear Gaussian model with process noise and exact Kalman filter / smoother posteriors
(the joint Gaussian of the trajectory conditioned on the observations up to t + lag). The ensemble mean
and covariance errors against them, averaged over the times, shrink like 1/M; the estimated gain makes
finite ensembles biased, so the fitted log-log slope of each error against M is reported (about -1).

    python benchmarks/convergence.py [--repeats 200] [--plot] [--out PATH]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag

sys.path.insert(0, str(Path(__file__).resolve().parent))
from environment import environment  # noqa: E402

from ensemble_da import GaussianSampler, Observations, generate_trajectory, run_sequential  # noqa: E402

M_GENERATION = (20, 50, 100, 200, 500, 1000)
M_ASSIMILATION = (20, 50, 100, 200, 500, 1000, 2000)


def kernel(points, length):
    x = np.atleast_2d(np.asarray(points, dtype=float).T).T / np.asarray(length, dtype=float)
    return np.exp(-((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=-1))


def grid(shape):
    return np.stack(np.meshgrid(*[np.arange(n, dtype=float) for n in shape], indexing='ij'), -1).reshape(-1, len(shape))


def _draws(sampler):
    return lambda M, rng: sampler.sample(M, rng=rng)


def _trajectory_draws(sampler, times, tau):
    T, n = len(times), sampler.size
    return lambda M, rng: generate_trajectory(np.zeros((T, n)), times, M, sampler=sampler, tau=tau,
                                              rng=rng).reshape(T * n, M)


def generation_cases():
    """{name: (draw(M, rng) -> (N, M) perturbations, exact covariance (N, N))}."""
    pts = np.random.default_rng(0).uniform(0, 10, (60, 2))
    std = np.linspace(0.5, 2.0, 60)
    times, tau = np.array([0.0, 0.2, 0.5, 1.0]), 0.5
    fft_grid = GaussianSampler.from_grid((16, 12), std=1.0, spacing=1.0, correlation_length=(3.0, 1.5))
    factor_grid = GaussianSampler.from_grid((50, 40), std=1.0, spacing=1.0, correlation_length=(15.0, 12.0))
    scattered = GaussianSampler.from_coordinates(pts, std=std, correlation_length=2.0)
    line = GaussianSampler.from_grid(30, std=1.0, spacing=1.0, correlation_length=4.0)
    return {
        'grid, FFT axes (16 x 12, L = 3, 1.5)': (_draws(fft_grid), kernel(grid((16, 12)), (3.0, 1.5))),
        'grid, harmonics-factor axes (50 x 40, L = 15, 12)': (_draws(factor_grid),
                                                             kernel(grid((50, 40)), (15.0, 12.0))),
        'scattered coordinates (60 points)': (_draws(scattered), std[:, None] * kernel(pts, 2.0) * std[None, :]),
        'AR(1) trajectory (4 dates x 30 points)': (
            _trajectory_draws(line, times, tau),
            np.kron(np.exp(-np.abs(np.subtract.outer(times, times)) / tau), kernel(np.arange(30.0), 4.0))),
    }


def generation(repeats, rng):
    out = []
    for name, (draw, B) in generation_cases().items():
        trace, frob = np.trace(B), np.sum(B ** 2)
        for M in M_GENERATION:
            em, ec = [], []
            for _ in range(repeats):
                E = draw(M, rng)
                em.append(np.sum(E.mean(axis=1) ** 2) / (trace / M))
                ec.append(np.sum((np.cov(E) - B) ** 2) / ((frob + trace ** 2) / (M - 1)))
            out.append({'case': name, 'M': M, 'repeats': repeats,
                        **{f'{k}_ratio': float(np.mean(v)) for k, v in (('mean', em), ('covariance', ec))},
                        **{f'{k}_ratio_ci95': float(1.96 * np.std(v, ddof=1) / np.sqrt(repeats)) for k, v in
                           (('mean', em), ('covariance', ec))}})
            r = out[-1]
            print(f"{name:<44} M={M:5d}  mean error / theory {r['mean_ratio']:.3f} ± {r['mean_ratio_ci95']:.3f}"
                  f"   covariance error / theory {r['covariance_ratio']:.3f} ± {r['covariance_ratio_ci95']:.3f}")
    return out


# linear Gaussian model of tests/test_sequential.py
TIMES = [0.0, 0.3, 0.5, 1.0, 1.2]
A = np.array([[0.95, 0.3], [-0.1, 0.9]])
Q = np.array([[0.05, 0.01], [0.01, 0.08]])
M0, P0 = np.array([1.0, -0.5]), np.array([[1.0, 0.3], [0.3, 0.5]])
OBS = {0.0: Observations([0.8], [1], [[0.2]]), 0.3: Observations([1.3], [0], [[0.1]]),
       1.0: Observations([0.4, 0.2], [0, 1], [[0.3, 0.05], [0.05, 0.2]]), 1.2: Observations([0.1], [1], [[0.1]])}


def exact(lag):
    """{t: (mean, covariance)} of the state at t given the observations up to t + lag."""
    T, n = len(TIMES), 2
    mean, cov = np.zeros(T * n), np.zeros((T * n, T * n))
    mean[:n], cov[:n, :n] = M0, P0
    for k in range(1, T):
        b, p = slice(k * n, (k + 1) * n), slice((k - 1) * n, k * n)
        mean[b] = A @ mean[p]
        cov[b, :k * n] = A @ cov[p, :k * n]
        cov[:k * n, b] = cov[b, :k * n].T
        cov[b, b] = A @ cov[p, p] @ A.T + Q
    out = {}
    for j, t in enumerate(TIMES):
        used = [k for k, s in enumerate(TIMES) if s in OBS and s - t <= lag]
        rows = [k * n + i for k in used for i in OBS[TIMES[k]].indices]
        y = np.concatenate([OBS[TIMES[k]].values for k in used])
        R = block_diag(*(OBS[TIMES[k]].covariance for k in used))
        K = np.linalg.solve(cov[np.ix_(rows, rows)] + R, cov[rows]).T
        mu, P = mean + K @ (y - mean[rows]), cov - K @ cov[rows]
        out[t] = mu[j * n:(j + 1) * n], P[j * n:(j + 1) * n, j * n:(j + 1) * n]
    return out


def _model(LQ, noise):
    return lambda X, t0, t1: A @ X + LQ @ noise.standard_normal(X.shape)


def assimilation(repeats, rng):
    out, LQ, L0 = [], np.linalg.cholesky(Q), np.linalg.cholesky(P0)
    for lag in (0.0, np.inf):
        reference = exact(lag)
        for M in M_ASSIMILATION:
            em, ec = [], []
            for _ in range(repeats):
                X0 = M0[:, None] + L0 @ rng.standard_normal((2, M))
                model = _model(LQ, np.random.default_rng(rng.integers(2 ** 63)))
                res = run_sequential(model, X0, TIMES, OBS, lag=lag, rng=rng.integers(2 ** 63))
                em.append(np.mean([np.sum((res.smoothed[t].mean(axis=1) - mu) ** 2)
                                   for t, (mu, _) in reference.items()]))
                ec.append(np.mean([np.sum((np.cov(res.smoothed[t]) - P) ** 2) for t, (_, P) in reference.items()]))
            out.append({'mode': 'filter' if lag == 0 else 'smoother (lag inf)', 'M': M, 'repeats': repeats,
                        'mean_error': float(np.mean(em)), 'covariance_error': float(np.mean(ec)),
                        'mean_error_ci95': float(1.96 * np.std(em, ddof=1) / np.sqrt(repeats)),
                        'covariance_error_ci95': float(1.96 * np.std(ec, ddof=1) / np.sqrt(repeats))})
            print(f"{out[-1]['mode']:<20} M={M:5d}  E|mean - exact|^2 {out[-1]['mean_error']:.2e}"
                  f"   E|cov - exact|_F^2 {out[-1]['covariance_error']:.2e}")
    slopes = {}
    for mode in ('filter', 'smoother (lag inf)'):
        rows = [r for r in out if r['mode'] == mode]
        logM = np.log([r['M'] for r in rows])
        slopes[mode] = {k: float(np.polyfit(logM, np.log([r[k] for r in rows]), 1)[0])
                        for k in ('mean_error', 'covariance_error')}
        print(f'{mode}: log-log slope of the errors against M  {slopes[mode]}')
    return out, slopes


def plot(gen, assim, path):
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for name in dict.fromkeys(r['case'] for r in gen):
        rows = [r for r in gen if r['case'] == name]
        ax1.errorbar([r['M'] for r in rows], [r['covariance_ratio'] for r in rows],
                     yerr=[r['covariance_ratio_ci95'] for r in rows], marker='o', capsize=3, label=name)
    ax1.axhline(1.0, color='k', lw=0.8)
    ax1.set(xscale='log', xlabel='ensemble size M', ylabel='covariance error / theory', title='generation')
    ax1.legend(fontsize=7)
    for mode in dict.fromkeys(r['mode'] for r in assim):
        rows = [r for r in assim if r['mode'] == mode]
        Ms = np.array([r['M'] for r in rows])
        ax2.errorbar(Ms, [r['covariance_error'] for r in rows], yerr=[r['covariance_error_ci95'] for r in rows],
                     marker='o', capsize=3, label=f'{mode}: covariance')
        ax2.errorbar(Ms, [r['mean_error'] for r in rows], yerr=[r['mean_error_ci95'] for r in rows],
                     marker='s', ls='--', capsize=3, label=f'{mode}: mean')
    ax2.plot(Ms, rows[0]['covariance_error'] * Ms[0] / Ms, 'k:', label='1/M')
    ax2.set(xscale='log', yscale='log', xlabel='ensemble size M', ylabel='error vs exact posterior',
            title='filter and smoother')
    ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--repeats', type=int, default=200, help='independent repetitions per ensemble size')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--plot', action='store_true', help='also write <out>.png (needs matplotlib)')
    p.add_argument('--out', default=str(Path(__file__).resolve().parent / 'results' / 'convergence'))
    args = p.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    gen = generation(args.repeats, rng)
    assim, slopes = assimilation(args.repeats, rng)
    out = Path(args.out)
    out.with_suffix('.json').write_text(json.dumps({'environment': environment(), 'seed': args.seed,
                                                     'generation': gen, 'assimilation': assim, 'slopes': slopes},
                                                    indent=2))
    with open(out.with_suffix('.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['part', 'case', 'M', 'repeats', 'mean', 'mean_ci95', 'covariance', 'covariance_ci95'])
        for r in gen:
            w.writerow(['generation (error / theory)', r['case'], r['M'], r['repeats'], r['mean_ratio'],
                        r['mean_ratio_ci95'], r['covariance_ratio'], r['covariance_ratio_ci95']])
        for r in assim:
            w.writerow(['assimilation (error vs exact)', r['mode'], r['M'], r['repeats'], r['mean_error'],
                        r['mean_error_ci95'], r['covariance_error'], r['covariance_error_ci95']])
    if args.plot:
        plot(gen, assim, out.with_suffix('.png'))
    print(f'written {out.with_suffix(".json")}, {out.with_suffix(".csv")}' + (', .png' if args.plot else ''))


if __name__ == '__main__':
    main()
