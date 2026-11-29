"""Timing protocol shared by the benchmarks: command line, BLAS thread pinning, interleaved samples.

parse_and_pin() must run before NumPy is imported (it sets the BLAS thread variables); NumPy is
therefore imported inside measure() only.
"""
from __future__ import annotations

import argparse
import os
import time
import timeit

THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
               'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
SAMPLE_SECONDS = 0.005


def parse_and_pin(description, repeats, warmup, argv=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--threads', type=int, default=1, help='BLAS threads (default 1)')
    p.add_argument('--repeats', type=int, default=repeats, help=f'timed samples per stage (default {repeats})')
    p.add_argument('--warmup', type=int, default=warmup, help=f'untimed warm-up calls per stage (default {warmup})')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--quick', action='store_true', help='small configurations, for smoke tests')
    p.add_argument('--out', default=None, help='output path without extension')
    args = p.parse_args(argv)
    for var in THREAD_VARS:
        os.environ[var] = str(args.threads)
    return args


def _calls_per_sample(timer):
    k = 1
    while timer.timeit(k) < SAMPLE_SECONDS and k < 4096:
        k *= 2
    return k


def measure(fns, repeats, warmup):
    """Interleaved timing: every repeat takes one sample of each stage in turn; each sample averages
    enough calls to last SAMPLE_SECONDS (timeit, garbage collector off during the calls)."""
    import numpy as np

    for fn in fns.values():
        for _ in range(warmup):
            fn()
    timers = {name: timeit.Timer(fn) for name, fn in fns.items()}
    calls = {name: _calls_per_sample(timer) for name, timer in timers.items()}
    wall = {name: [] for name in fns}
    cpu = {name: [] for name in fns}
    for _ in range(repeats):
        for name, timer in timers.items():
            c0 = time.process_time()
            dt = timer.timeit(calls[name])
            wall[name].append(dt / calls[name])
            cpu[name].append((time.process_time() - c0) / dt)
    stats = {}
    for name, s in wall.items():
        s = np.asarray(s)
        stats[name] = {'median_s': float(np.median(s)), 'p25_s': float(np.percentile(s, 25)),
                       'p75_s': float(np.percentile(s, 75)), 'min_s': float(s.min()), 'max_s': float(s.max()),
                       'repeats': repeats, 'calls_per_sample': calls[name],
                       'cpu_wall_ratio': float(np.median(cpu[name]))}
    return stats
