"""Command-line interface on .npz arrays."""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np

from ensemble_da import assimilate, cli


def _write_case(path, operator=False):
    rng = np.random.default_rng(0)
    Xf = np.exp(0.2 * rng.standard_normal((10, 6)))
    H = np.array([1, 5, 8])
    arrays = {'forecast': Xf, 'observations': Xf.mean(axis=1)[H] * 1.1, 'observation_covariance': 0.01 * np.eye(3)}
    if operator:                                    # averages of two neighbouring components
        arrays['observation_operator'] = 0.5 * (np.eye(10)[H] + np.eye(10)[H + 1])
        arrays['localization'] = np.exp(-np.abs(np.subtract.outer(np.arange(10), np.arange(10))) / 3.0)
    else:
        arrays['observation_indices'] = H
    np.savez(path, **arrays)
    return arrays


def test_assimilate_command_matches_the_api(tmp_path):
    a = _write_case(tmp_path / 'case.npz')
    assert cli.main(['assimilate', str(tmp_path / 'case.npz'), '-o', str(tmp_path / 'out'), '--no-perturb']) == 0
    expected = assimilate(a['forecast'], a['observations'], a['observation_indices'], a['observation_covariance'], perturb=False)
    assert np.allclose(np.load(tmp_path / 'out.npz')['analysis'], expected.analysis)
    assert json.loads((tmp_path / 'out.json').read_text())['n_obs'] == 3


def test_operator_localization_transform_and_seed_reach_the_api(tmp_path):
    a = _write_case(tmp_path / 'case.npz', operator=True)
    assert cli.main(['assimilate', str(tmp_path / 'case.npz'), '-o', str(tmp_path / 'out'),
                     '--transform', 'log', '--seed', '3']) == 0
    expected = assimilate(a['forecast'], a['observations'], a['observation_operator'], a['observation_covariance'],
                          localization=a['localization'], transform='log', rng=3)
    assert np.allclose(np.load(tmp_path / 'out.npz')['analysis'], expected.analysis)


def test_dotted_output_names_stay_distinct_and_the_input_is_protected(tmp_path):
    _write_case(tmp_path / 'case.npz')
    for name in ('member.1', 'member.2'):
        assert cli.main(['assimilate', str(tmp_path / 'case.npz'), '-o', str(tmp_path / name)]) == 0
    assert (tmp_path / 'member.1.npz').exists() and (tmp_path / 'member.2.npz').exists()
    assert cli.main(['assimilate', str(tmp_path / 'case.npz'), '-o', str(tmp_path / 'case')]) == 1
    assert 'forecast' in np.load(tmp_path / 'case.npz')


def test_missing_operator_is_a_clean_error(tmp_path, capsys):
    np.savez(tmp_path / 'bad.npz', forecast=np.zeros((3, 2)), observations=np.zeros(1), observation_covariance=np.eye(1))
    assert cli.main(['assimilate', str(tmp_path / 'bad.npz'), '-o', str(tmp_path / 'out')]) == 1
    assert 'observation_indices' in capsys.readouterr().err


def test_version_from_an_unrelated_directory(tmp_path):
    out = subprocess.run([sys.executable, '-m', 'ensemble_da', '--version'], cwd=tmp_path, capture_output=True, text=True)
    assert out.returncode == 0 and 'ensemble-da' in out.stdout


def _window_case():
    """Two times, one observation each: the inputs of assimilate-window without target_index and offsets."""
    X = np.ones((2, 4, 3)) + np.random.default_rng(0).standard_normal((2, 4, 3))
    return {'forecasts': X, 'times': [0.0, 1.0], 'observations': [1.0, 1.2], 'observation_indices': [0, 1],
            'covariance_blocks': [0.1, 0.1]}


def _run(*args):
    return cli.main([str(a) for a in args])


def test_sample_then_assimilate(tmp_path):
    from ensemble_da import GaussianSampler, generate_ensemble
    state = np.linspace(1.0, 2.0, 10)
    np.savez(tmp_path / 'prior.npz', state=state, std=0.2)
    assert _run('sample', tmp_path / 'prior.npz', '-o', tmp_path / 'ens', '--members', 6, '--seed', 3,
                '--transform', 'log') == 0
    with np.load(tmp_path / 'ens.npz') as out:
        X = out['forecast']
    expected = generate_ensemble(state, 6, sampler=GaussianSampler.from_std(0.2, size=10), transform='log', rng=3)
    assert np.array_equal(X, expected)
    np.savez(tmp_path / 'case.npz', forecast=X, observations=[1.5], observation_indices=[4],
             observation_covariance=[[0.01]])
    assert _run('assimilate', tmp_path / 'case.npz', '-o', tmp_path / 'an', '--transform', 'log', '--seed', 1) == 0


def test_sample_grid_error_model_and_recorded_entropy(tmp_path):
    from ensemble_da import GaussianSampler, generate_ensemble
    np.savez(tmp_path / 'grid.npz', state=np.zeros(12), shape=[3, 4], spacing=[1.0, 2.0], std=0.5,
             correlation_length=[2.0, 3.0], periodic=[False, True])
    assert _run('sample', tmp_path / 'grid.npz', '-o', tmp_path / 'g', '--members', 4, '--oversample', 3) == 0
    info = json.loads((tmp_path / 'g.json').read_text())
    assert info['error_model'] == 'shape' and isinstance(info['seed'], int) and info['oversample'] == 3
    sampler = GaussianSampler.from_grid((3, 4), std=0.5, spacing=(1.0, 2.0), correlation_length=(2.0, 3.0),
                                        periodic=(False, True))
    with np.load(tmp_path / 'g.npz') as out:                    # the recorded entropy reproduces the run
        assert np.allclose(out['forecast'], generate_ensemble(np.zeros(12), 4, sampler=sampler, rng=info['seed'],
                                                              oversample=3))


def test_conflicting_error_models_are_rejected(tmp_path, capsys):
    np.savez(tmp_path / 'bad.npz', state=np.zeros(2), covariance=np.eye(2), factor=np.eye(2))
    assert _run('sample', tmp_path / 'bad.npz', '-o', tmp_path / 'x', '--members', 2) == 1
    assert 'exactly one error model' in capsys.readouterr().err


def test_sample_trajectory_then_assimilate_window(tmp_path):
    from ensemble_da import Localization, Observations, assimilate_window
    T, n = 3, 8
    np.savez(tmp_path / 'traj.npz', states=np.ones((T, n)) * [[1.0], [1.2], [1.4]], times=[0.0, 0.5, 1.0],
             coordinates=np.arange(n, dtype=float), std=0.3, correlation_length=2.0)
    assert _run('sample-trajectory', tmp_path / 'traj.npz', '-o', tmp_path / 'tr', '--members', 5, '--tau', 0.7,
                '--transform', 'log', '--seed', 4) == 0
    with np.load(tmp_path / 'tr.npz') as out:
        X, times = out['forecasts'], out['times']
    assert X.shape == (T, n, 5)
    obs = [Observations([1.1, 1.3], [1, 6], np.diag([0.01, 0.02])), Observations.empty(),
           Observations([1.5], [3], [[0.01]])]
    offsets = np.array([0, 2, 2, 3])
    blocks = np.concatenate([o.covariance.ravel() for o in obs])
    loc = {'horizontal': np.arange(n, dtype=float), 'horizontal_radius': 3.0, 'time_radius': 1.0,
           'metric': 'euclidean'}
    np.savez(tmp_path / 'win.npz', forecasts=X, times=times, target_index=1, offsets=offsets,
             covariance_blocks=blocks, observations=np.concatenate([o.values for o in obs]),
             observation_indices=np.concatenate([o.indices for o in obs]), **loc)
    assert _run('assimilate-window', tmp_path / 'win.npz', '-o', tmp_path / 'wa', '--transform', 'log',
                '--seed', 9) == 0
    order = [0, 2, 1]
    expected = assimilate_window([X[k] for k in order], [obs[k] for k in order], times[order],
                                 localization=Localization(**loc), transform='log', rng=9).analysis
    with np.load(tmp_path / 'wa.npz') as out:
        assert np.allclose(out['analysis'], expected, rtol=0, atol=1e-14)
    np.savez(tmp_path / 'bad.npz', forecasts=X, times=times, target_index=1, offsets=offsets[:-1],
             covariance_blocks=blocks, observations=np.ones(3), observation_indices=[1, 6, 3])
    assert _run('assimilate-window', tmp_path / 'bad.npz', '-o', tmp_path / 'wb') == 1


def test_inconsistent_inputs_are_rejected(tmp_path, capsys):
    np.savez(tmp_path / 'stray.npz', state=np.zeros(5), std=0.1, spacing=1.0,   # correlation without shape
             correlation_length=2.0)
    assert _run('sample', tmp_path / 'stray.npz', '-o', tmp_path / 'x', '--members', 2) == 1
    assert "do not belong to the 'std' error model" in capsys.readouterr().err
    case = _window_case()
    np.savez(tmp_path / 'off.npz', target_index=1, offsets=[1, 1, 2], **case)          # offsets must start at 0
    assert _run('assimilate-window', tmp_path / 'off.npz', '-o', tmp_path / 'y') == 1
    for index in (1, -1):                                                             # -1 is the last time
        np.savez(tmp_path / f'w{index}.npz', target_index=index, offsets=[0, 1, 2], **case)
        assert _run('assimilate-window', tmp_path / f'w{index}.npz', '-o', tmp_path / f'r{index}', '--seed', 3) == 0
    assert json.loads((tmp_path / 'r-1.json').read_text()) == json.loads((tmp_path / 'r1.json').read_text())


def test_target_out_of_range_and_standard_json(tmp_path):
    case = {**_window_case(), 'offsets': [0, 1, 2]}
    np.savez(tmp_path / 'far.npz', target_index=2, **case)
    assert _run('assimilate-window', tmp_path / 'far.npz', '-o', tmp_path / 'f') == 1
    np.savez(tmp_path / 'traj.npz', states=np.zeros((2, 3)), times=[0.0, 1.0], std=0.1)
    assert _run('sample-trajectory', tmp_path / 'traj.npz', '-o', tmp_path / 't', '--members', 2, '--tau', 'inf') == 0
    text = (tmp_path / 't.json').read_text()
    assert json.loads(text)['tau'] == 'inf' and 'Infinity' not in text


def test_fractional_target_and_bad_offsets_are_rejected(tmp_path):
    case = _window_case()
    for name, extra in (('frac', {'target_index': 1.9, 'offsets': [0, 1, 2]}),
                        ('float_offsets', {'target_index': 1, 'offsets': [0.0, 1.0, 2.0]}),
                        ('decreasing', {'target_index': 1, 'offsets': [0, 3, 2]})):
        np.savez(tmp_path / f'{name}.npz', **case, **extra)
        assert _run('assimilate-window', tmp_path / f'{name}.npz', '-o', tmp_path / f'out_{name}') == 1
