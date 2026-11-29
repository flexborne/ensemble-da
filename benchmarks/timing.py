"""Timing protocol shared by the benchmarks: command line, BLAS thread pinning, interleaved samples.

parse_and_pin() must run before NumPy is imported (it sets the BLAS thread variables); NumPy is
therefore imported inside measure() only.
"""
from __future__ import annotations

import argparse
import gc
import os
import time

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


def _calls_per_sample(fn):
    k = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(k):
            fn()
        if time.perf_counter() - t0 >= SAMPLE_SECONDS or k >= 4096:
            return k
        k *= 2


def measure(fns, repeats, warmup):
    """Interleaved timing: every repeat takes one sample of each stage in turn; each sample averages
    enough calls to last SAMPLE_SECONDS; the garbage collector is off while timing."""
    import numpy as np

    for fn in fns.values():
        for _ in range(warmup):
            fn()
    calls = {name: _calls_per_sample(fn) for name, fn in fns.items()}
    wall = {name: [] for name in fns}
    cpu = {name: [] for name in fns}
    gc.collect()
    gc.disable()
    try:
        for _ in range(repeats):
            for name, fn in fns.items():
                c0, t0 = time.process_time(), time.perf_counter()
                for _ in range(calls[name]):
                    fn()
                dt = time.perf_counter() - t0
                wall[name].append(dt / calls[name])
                cpu[name].append((time.process_time() - c0) / dt)
    finally:
        gc.enable()
    stats = {}
    for name, s in wall.items():
        s = np.asarray(s)
        stats[name] = {'median_s': float(np.median(s)), 'p25_s': float(np.percentile(s, 25)),
                       'p75_s': float(np.percentile(s, 75)), 'min_s': float(s.min()), 'max_s': float(s.max()),
                       'repeats': repeats, 'calls_per_sample': calls[name],
                       'cpu_wall_ratio': float(np.median(cpu[name]))}
    return stats
