"""Timing, memory and accuracy of ensemble generation (GaussianSampler, generate_trajectory).

Configurations: dense covariance factors (eigendecomposition), a low-rank factor, independent errors,
FFT circulant embedding on 1-D, 2-D (open and periodic), 3-D and long-correlation grids, and AR(1)
trajectories. Measured separately: preparation (factor or spectra), one `sample` call of M members,
peak traced memory of each, and accuracy - the relative error of the factor's covariance for dense
models, the sample variance against the target for all.

    python benchmarks/benchmark_sampling.py [--threads 1] [--repeats 10] [--warmup 1] [--quick] [--out PATH]
"""
from __future__ import annotations

import argparse
import os
import sys

THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
               'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--threads', type=int, default=1, help='BLAS threads (default 1)')
    p.add_argument('--repeats', type=int, default=10, help='timed samples per stage (default 10)')
    p.add_argument('--warmup', type=int, default=1, help='untimed warm-up calls per stage (default 1)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--quick', action='store_true', help='small configurations, for smoke tests')
    p.add_argument('--out', default=None, help='output path without extension')
    return p.parse_args(argv)


if __name__ == '__main__':                     # must happen before NumPy loads its BLAS
    ARGS = _parse(sys.argv[1:])
    for _var in THREAD_VARS:
        os.environ[_var] = str(ARGS.threads)

import csv  # noqa: E402
import json  # noqa: E402
import tracemalloc  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_analysis import _measure  # noqa: E402
from environment import environment  # noqa: E402

from ensemble_da import GaussianSampler, gaussian_covariance, generate_trajectory  # noqa: E402


def _dense(n):
    return lambda: GaussianSampler.from_coordinates(np.linspace(0.0, 1.0, n), std=1.0, correlation_length=0.05)


def _grid(shape, length, periodic=False):
    return lambda: GaussianSampler.from_grid(shape, std=1.0, spacing=1.0, correlation_length=length, periodic=periodic)


def configs(quick):
    """(label, n, M, build) with build() -> GaussianSampler; trajectories add T."""
    rng = np.random.default_rng(1)
    low_rank = rng.standard_normal((1000, 50)) / np.sqrt(50)
    if quick:
        return [('dense', 100, 20, _dense(100), None), ('fft 1-D', 4096, 20, _grid(4096, 20.0), None),
                ('trajectory', 1024, 20, _grid(1024, 10.0), 8)]
    return [
        ('dense', 100, 50, _dense(100), None),
        *[('dense', 1000, M, _dense(1000), None) for M in (20, 50, 100)],
        ('dense', 2000, 50, _dense(2000), None),
        ('low-rank factor r=50', 1000, 50, lambda: GaussianSampler.from_factor(low_rank), None),
        ('independent', 1000, 50, lambda: GaussianSampler.from_std(np.ones(1000)), None),
        ('fft 1-D L=50', 100_000, 50, _grid(100_000, 50.0), None),
        ('fft 2-D L=10', 256 * 256, 50, _grid((256, 256), 10.0), None),
        ('fft 2-D periodic L=10', 256 * 256, 50, _grid((256, 256), 10.0, periodic=True), None),
        ('fft 3-D L=4', 64 * 64 * 32, 20, _grid((64, 64, 32), 4.0), None),
        ('fft 2-D long L=500', 128 * 128, 4, _grid((128, 128), 500.0), None),
        *[('trajectory', 4096, 50, _grid(4096, 20.0), T) for T in (8, 32, 100)],
    ]


def _peak(fn):
    tracemalloc.start()
    try:
        result = fn()
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def run_config(label, n, M, build, T, args):
    sampler, prep_bytes = _peak(build)
    times = np.linspace(0.0, 1.0, T) if T else None
    if T:
        states = np.zeros((T, n))
        draw = lambda: generate_trajectory(states, times, M, sampler=sampler, tau=0.3, rng=args.seed)  # noqa: E731
    else:
        draw = lambda: sampler.sample(M, rng=args.seed)  # noqa: E731
    E, sample_bytes = _peak(draw)
    timings = _measure({'prepare': build, 'sample': draw}, args.repeats, args.warmup)
    r = {'config': label, 'n': n, 'M': M, 'T': T, 'noise_per_member': sampler._noise_size,
         'timings': timings, 'peak_bytes': {'prepare': prep_bytes, 'sample': sample_bytes},
         'output_bytes': int(E.nbytes), 'variance_ratio': float(np.mean(E ** 2) / np.mean(sampler.variance))}
    if label == 'dense':
        A = sampler._apply(np.eye(sampler._noise_size))
        C = gaussian_covariance(np.linspace(0.0, 1.0, n), std=1.0, correlation_length=0.05)
        r['factor_rel_error'] = float(np.linalg.norm(A @ A.T - C) / np.linalg.norm(C))
    return r


def main():
    args = ARGS
    out = Path(args.out) if args.out else Path(__file__).resolve().parent / 'results' / 'sampling'
    results = []
    for cfg in configs(args.quick):
        r = run_config(*cfg, args)
        results.append(r)
        t = r['timings']
        extra = f"  factor err {r['factor_rel_error']:.1e}" if 'factor_rel_error' in r else ''
        dates = f" T={r['T']:3d}" if r['T'] else ''
        print(f"{r['config']:<22} n={r['n']:7d} M={r['M']:3d}{dates}  "
              f"prepare {t['prepare']['median_s'] * 1e3:9.2f} ms  sample {t['sample']['median_s'] * 1e3:9.2f} ms  "
              f"peak {r['peak_bytes']['sample'] / 2 ** 20:7.1f} MiB  var ratio {r['variance_ratio']:.3f}{extra}")
    protocol = {'dense': 'Gaussian correlation, length 0.05 on n points of [0, 1], std 1 (from_coordinates)',
                'grids': 'unit spacing, std 1; correlation lengths in grid steps as labelled',
                'trajectory': 'AR(1) perturbations, tau 0.3, T dates on [0, 1]',
                'variance_ratio': 'mean of e^2 over the sample / mean target variance (statistical, about 1)',
                'peak_bytes': 'tracemalloc peak during one call (NumPy allocations), output included',
                'seed': args.seed, 'threads': args.threads, 'repeats': args.repeats, 'warmup': args.warmup,
                'timer': 'time.perf_counter; prepare and sample interleaved; each sample averages calls lasting '
                         '>= 5 ms; garbage collector disabled while timing'}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix('.json').write_text(json.dumps({'environment': environment(), 'protocol': protocol,
                                                     'results': results}, indent=2))
    with open(out.with_suffix('.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['config', 'n', 'M', 'T', 'stage', 'median_s', 'p25_s', 'p75_s', 'peak_bytes', 'variance_ratio'])
        for r in results:
            for stage, s in r['timings'].items():
                w.writerow([r['config'], r['n'], r['M'], r['T'] or '', stage, s['median_s'], s['p25_s'], s['p75_s'],
                            r['peak_bytes'][stage], r['variance_ratio']])
    print(f'written {out.with_suffix(".json")} and {out.with_suffix(".csv")}')


if __name__ == '__main__':
    main()
