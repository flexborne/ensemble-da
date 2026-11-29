"""Command-line interface on arrays stored in .npz files; thin wrappers over the Python API.

assimilate        : forecast (n, M), observations (p,), observation_covariance (p, p), and either
                    observation_indices (p,) or observation_operator (p, n); optional localization (n, n).
assimilate-window : forecasts (T, n, M), times (T,), target_index, observations and observation_indices
                    (p_total,) with offsets (T + 1,) per time, covariance_blocks (sum of p_k^2, each block
                    flattened in C order); optional Localization fields (horizontal, vertical,
                    horizontal_radius, vertical_radius, time_radius, metric, decoupled).
sample            : state (n,) and one error model -> forecast (n, M), ready for `assimilate`.
sample-trajectory : states (T, n), times (T,) and one error model -> forecasts (T, n, M), times.
Error models (exactly one): std; covariance; factor; coordinates + std + correlation_length; or
shape + spacing + std + correlation_length (+ periodic).
Outputs: <output>.npz and <output>.json (diagnostics or generation settings; non-finite numbers are
written as the strings "nan", "inf", "-inf", so the JSON stays standard).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from operator import index
from pathlib import Path

import numpy as np

from . import __version__
from .assimilate import assimilate, assimilate_window
from .covariance import Localization
from .observations import Observations
from .sampling import LOG_CENTERS, GaussianSampler, generate_ensemble, generate_trajectory
from .transform import TRANSFORMS

ERROR_MODELS = {'factor': {'factor'}, 'covariance': {'covariance'},           # model -> its keys; else 'std'
                'coordinates': {'coordinates', 'std', 'correlation_length'},
                'shape': {'shape', 'spacing', 'std', 'correlation_length', 'periodic'}, 'std': {'std'}}
LOCALIZATION_FIELDS = ('horizontal', 'vertical', 'horizontal_radius', 'vertical_radius', 'time_radius',
                       'metric', 'decoupled')


def _write(args, arrays, info) -> int:
    base = args.output.removesuffix('.npz').removesuffix('.json')
    npz, js = Path(base + '.npz'), Path(base + '.json')
    if npz.resolve() == Path(args.input).resolve():
        raise ValueError(f'output {npz} would overwrite the input')
    np.savez(npz, **arrays)
    finite = {k: str(v) if isinstance(v, float) and not math.isfinite(v) else v for k, v in info.items()}
    js.write_text(json.dumps(finite, indent=2, allow_nan=False))
    print(f'{", ".join(arrays)} written to {npz} ({js})')
    return 0


def _sampler(data, n):
    models = [k for k in ERROR_MODELS if k != 'std' and k in data]
    if len(models) > 1:
        raise ValueError(f'give exactly one error model, got {models}')
    model = models[0] if models else 'std'
    stray = (set(data) & set().union(*ERROR_MODELS.values())) - ERROR_MODELS[model]
    if stray:                                       # would be ignored silently
        raise ValueError(f'keys {sorted(stray)} do not belong to the {model!r} error model')
    if model == 'factor':
        return GaussianSampler.from_factor(data['factor']), model
    if model == 'covariance':
        return GaussianSampler.from_covariance(data['covariance']), model
    if model == 'coordinates':
        return GaussianSampler.from_coordinates(data['coordinates'], std=data['std'],
                                                correlation_length=data['correlation_length']), model
    if model == 'shape':
        return GaussianSampler.from_grid(data['shape'], std=data['std'], spacing=data['spacing'],
                                         correlation_length=data['correlation_length'],
                                         periodic=data.get('periodic', False)), model
    return GaussianSampler.from_std(data['std'], size=n), model


def _generation_info(args, model, seed) -> dict:
    return {'members': args.members, 'transform': args.transform, 'log_center': args.log_center,
            'error_model': model, 'seed': seed, 'version': __version__}


def _rng(args):
    seq = np.random.SeedSequence(args.seed)        # without --seed the drawn entropy is recorded
    return np.random.default_rng(seq), seq.entropy


def _cmd_sample(args) -> int:
    with np.load(args.input) as data:
        state = data['state']
        sampler, model = _sampler(data, state.size)
    rng, seed = _rng(args)
    X = generate_ensemble(state, args.members, sampler=sampler, transform=args.transform,
                          log_center=args.log_center, rng=rng, oversample=args.oversample)
    return _write(args, {'forecast': X}, {**_generation_info(args, model, seed), 'oversample': args.oversample})


def _cmd_sample_trajectory(args) -> int:
    with np.load(args.input) as data:
        states, times = data['states'], data['times']
        sampler, model = _sampler(data, states.shape[1])
    rng, seed = _rng(args)
    X = generate_trajectory(states, times, args.members, sampler=sampler, tau=args.tau, transform=args.transform,
                            log_center=args.log_center, rng=rng)
    return _write(args, {'forecasts': X, 'times': times}, {**_generation_info(args, model, seed), 'tau': args.tau})


def _cmd_assimilate(args) -> int:
    with np.load(args.input) as data:
        if 'observation_indices' in data:
            H = data['observation_indices']
        elif 'observation_operator' in data:
            H = data['observation_operator']
        else:
            raise KeyError('input needs observation_indices or observation_operator')
        result = assimilate(data['forecast'], data['observations'], H, data['observation_covariance'],
                            localization=data.get('localization'),
                            transform=args.transform, perturb=not args.no_perturb, rng=args.seed)
    return _write(args, {'analysis': result.analysis}, result.diagnostics)


def _cmd_assimilate_window(args) -> int:
    with np.load(args.input) as data:
        forecasts, times = data['forecasts'], data['times']
        target = range(len(times))[index(data['target_index'])]     # Python indexing: -1 is the last time
        values, indices, offsets = data['observations'], data['observation_indices'], data['offsets']
        blocks = data['covariance_blocks']
        sizes = np.diff(offsets)
        if offsets.size != len(times) + 1 or offsets[0] != 0 or offsets[-1] != values.size or np.any(sizes < 0):
            raise ValueError('offsets must be T + 1 non-decreasing integers from 0 to p_total')
        if len(forecasts) != len(times):            # extra forecasts would be ignored silently
            raise ValueError(f'{len(forecasts)} forecasts for {len(times)} times')
        cut = offsets[1:-1]
        obs = [Observations(y, i, R.reshape(p, p)) for y, i, R, p in
               zip(np.split(values, cut), np.split(indices, cut), np.split(blocks, np.cumsum(sizes ** 2)[:-1]), sizes)]
        fields = {k: data[k].item() if data[k].ndim == 0 else data[k] for k in LOCALIZATION_FIELDS if k in data}
    order = [k for k in range(len(times)) if k != target] + [target]          # the target time last
    result = assimilate_window([forecasts[k] for k in order], [obs[k] for k in order], times[order],
                               localization=Localization(**fields) if fields else None, transform=args.transform,
                               perturb=not args.no_perturb, rng=args.seed)
    return _write(args, {'analysis': result.analysis}, result.diagnostics)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='ensemble-da', description='Ensemble Kalman analysis on NumPy arrays')
    p.add_argument('--version', action='version', version=f'ensemble-da {__version__}')
    sub = p.add_subparsers(dest='command', required=True)

    def command(name, func, help_text):
        c = sub.add_parser(name, help=help_text)
        c.add_argument('input', help='input .npz')
        c.add_argument('-o', '--output', required=True, help='output path (.npz and .json are written)')
        c.add_argument('--transform', choices=TRANSFORMS, default='none', help='analysis space (default: none)')
        c.add_argument('--seed', type=int, default=None, help='random seed')
        c.set_defaults(func=func)
        return c

    for name, func, text in (('assimilate', _cmd_assimilate, 'one analysis step'),
                             ('assimilate-window', _cmd_assimilate_window, 'smoother analysis of one window time')):
        command(name, func, text).add_argument('--no-perturb', action='store_true',
                                               help='deterministic: no observation perturbations')
    for name, func, text in (('sample', _cmd_sample, 'ensemble around one state'),
                             ('sample-trajectory', _cmd_sample_trajectory, 'ensembles around states at several times')):
        c = command(name, func, text)
        c.add_argument('--members', type=int, required=True, help='ensemble size M')
        c.add_argument('--log-center', choices=LOG_CENTERS, default='median', help="state is the median or the mean "
                       "(transform='log')")
        if name == 'sample':
            c.add_argument('--oversample', type=int, default=None, help='improved sampling: the M - 1 leading '
                           'modes of oversample * M draws (default: independent members)')
        if name == 'sample-trajectory':
            c.add_argument('--tau', type=float, required=True, help='time correlation of the errors (inf: constant)')
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:   # LinAlgError is a ValueError
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
