import json
import shutil
import sys
from dataclasses import replace
from datetime import date

import numpy as np
import pytest
from conftest import DATA, FAKE, MEASUREMENTS, MEMBERS, make_job

from poseidon_web import main, run_job
from poseidon_web.job import model_time
from poseidon_web.model import RESULT_FILES
from poseidon_web.state import read_state

START, JUL15, AUG01, AUG20, SEP01 = (model_time(date.fromisoformat(d)) for d in (
    '1986-07-01', '1986-07-15', '1986-08-01', '1986-08-20', '1986-09-01'))


def outputs(root):
    """Every published file's bytes, by path."""
    results = root / 'Python_results'
    return {p.relative_to(results).as_posix(): p.read_bytes() for p in sorted(results.rglob('*')) if p.is_file()}


def status(root):
    return json.loads((root / 'Python_results' / 'Python_status.json').read_text())


def row_times(*paths):
    """Model times of the rows of result files, one after another (rows keep 8 digits)."""
    return [float(line.split()[0]) for path in paths for line in path.read_text().splitlines()[2:]]


def test_calculation_publishes_a_folder_per_date_with_states_and_rows(tmp_path, installation):
    root = make_job(tmp_path / 'job')
    assert run_job(root, installation) == 0
    results = root / 'Python_results'
    assert (results / 'Python_end.txt').read_text() == '0\n' and status(root)['code'] == 0
    dates = ['1986-07-15', '1986-08-20', '1986-09-01']               # every measurement date and end_date
    assert sorted(p.name for p in results.iterdir() if p.is_dir()) == dates
    assert sorted(p.relative_to(results / dates[0]).as_posix() for p in (results / dates[0]).glob('*/*')) == [
        f'{d}/{h}' for d, h in MEMBERS]
    assert {p.name for p in (results / dates[0] / '1' / '0').iterdir()} == {'Initconc.dat', *RESULT_FILES}
    # the rows of the run to each date, from the previous one: 1986-07-01 (no start states), every 0.083 years
    # after it, the date
    assert [row_times(results / d / '2' / '1' / 'concwat_1Lay.txt') for d in dates] == [
        pytest.approx([START, JUL15], abs=1e-4), pytest.approx([START + 0.083, AUG20], abs=1e-4),
        pytest.approx([START + 0.166, SEP01], abs=1e-4)]
    for day, time, analysed in zip(dates, (JUL15, AUG20, SEP01), (True, True, False)):
        state = read_state(results / day / '2' / '1' / 'Initconc.dat')
        last = (results / day / '2' / '1' / 'concwat_1Lay.txt').read_text().splitlines()[-1]
        forecast = np.array(last.split()[1:], dtype=float)           # the fake writes the whole state in each row
        assert state.time == pytest.approx(time, abs=1e-9)
        assert np.allclose(state.values, forecast, rtol=1e-3) != analysed     # a state file keeps 4 digits
    analyses = json.loads((results / 'analysis.json').read_text())
    assert [a['date'] for a in analyses] == ['1986-07-15', '1986-08-20']
    assert [a['n_obs'] for a in analyses] == [2, 1] and all(a['n_members'] == 4 for a in analyses)
    assert all(a['residual_rms'] < a['innovation_rms'] for a in analyses)
    assert not [p for p in root.iterdir() if p.name.startswith('.poseidon-web-')]


@pytest.mark.parametrize('start, month', [('1986-08-01', AUG01 + 0.083),  # end_date, or an analysis date
                                          ('1986-07-15', JUL15 + 0.083)])
def test_series_continues_from_the_folder_of_a_date(tmp_path, installation, start, month):
    first = make_job(tmp_path / 'first', end_date='1986-08-01', measurements=MEASUREMENTS.rsplit('1986/08/20', 1)[0])
    assert run_job(first, installation) == 0
    second = make_job(tmp_path / 'second', start_date=start, end_date='1986-09-01',
                      measurements='Date,DegN,DegE,Value,Depth\n1986/08/20,41.5,31.0,1.1,50\n')
    shutil.copytree(first / 'Python_results' / start, second / 'Intermediate_Poseidons')     # the folder as it is
    assert run_job(second, installation) == 0
    results = second / 'Python_results'
    assert row_times(*(results / d / '1' / '1' / 'concwat_1Lay.txt' for d in ('1986-08-20', '1986-09-01'))) == (
        pytest.approx(sorted([month, AUG20, SEP01]), abs=1e-4))


def test_a_first_calculation_starts_from_given_states_and_parts_them_into_copies(tmp_path, installation):
    root = make_job(tmp_path / 'job', members=MEMBERS[:2], end_date='1986-08-01', perturbed_copies=2,
                    perturbation_gsd=1.5, perturbation_radius_km=300,
                    measurements=MEASUREMENTS.rsplit('1986/08/20', 1)[0])
    for d, h in MEMBERS[:2]:                                   # initial states from the web system at start_date
        (root / 'Intermediate_Poseidons' / str(d) / str(h)).mkdir(parents=True)
        shutil.copy(DATA / 'Initconc.dat', root / 'Intermediate_Poseidons' / str(d) / str(h))
    assert run_job(root, installation) == 0
    results = root / 'Python_results'
    assert sorted(p.parent.relative_to(results / '1986-08-01').as_posix()
                  for p in (results / '1986-08-01').rglob('Initconc.dat')) == ['1/0/1', '1/0/2', '1/1/1', '1/1/2']
    assert row_times(*(results / d / '1' / '1' / '2' / 'concwat_1Lay.txt' for d in ('1986-07-15', '1986-08-01'))) == (
        pytest.approx([JUL15, START + 0.083, AUG01], abs=1e-4))


def test_the_article_smoother_analyses_each_date_with_its_window(tmp_path, installation):
    root = make_job(tmp_path / 'job', smoother_window_months=1.3)      # +/- 39.6 days
    assert run_job(root, installation) == 0
    results = root / 'Python_results'
    analyses = json.loads((results / 'analysis.json').read_text())
    # 08-20 lies 36 days after 07-15, end_date 12 days after 08-20; end_date is forecast, not analysed
    assert [(a['date'], a['window_times'], a['n_obs']) for a in analyses] == [
        ('1986-07-15', ['1986-07-15', '1986-08-20'], 3), ('1986-08-20', ['1986-07-15', '1986-08-20', '1986-09-01'], 3)]
    assert all(a['residual_rms'] < a['innovation_rms'] for a in analyses)
    dates = ['1986-07-15', '1986-08-20', '1986-09-01']
    assert sorted(p.name for p in results.iterdir() if p.is_dir()) == dates
    times = row_times(*(results / d / '2' / '1' / 'concwat_1Lay.txt' for d in dates))
    assert len(times) == 6 and times == sorted(times)       # start_date, the final run of each interval, once


def test_perturbed_copies_part_at_the_first_measurement_date_and_continue_the_series(tmp_path, installation):
    copies = {'perturbed_copies': 3, 'perturbation_gsd': 1.5, 'perturbation_radius_km': 300}
    first = make_job(tmp_path / 'first', members=MEMBERS[:2], end_date='1986-08-01',
                     measurements=MEASUREMENTS.rsplit('1986/08/20', 1)[0], **copies)
    assert run_job(first, installation) == 0
    results = first / 'Python_results'
    # one run to the first measurement date (its row 07-15), then three: a month after 07-01, and 08-01
    shared, parted = ([(results / d / '1' / '0' / str(c) / 'concwat_1Lay.txt').read_text() for c in (1, 2, 3)]
                      for d in ('1986-07-15', '1986-08-01'))
    assert len(set(shared)) == 1 and len(set(parted)) == 3
    second = make_job(tmp_path / 'second', members=MEMBERS[:2], start_date='1986-08-01', end_date='1986-09-01',
                      measurements='Date,DegN,DegE,Value,Depth\n1986/08/20,41.5,31.0,1.1,50\n')
    shutil.copytree(results / '1986-08-01', second / 'Intermediate_Poseidons')
    assert run_job(second, installation) == 0                  # the copies go on as members, none made again
    assert sorted(p.relative_to(second / 'Python_results' / '1986-09-01').as_posix()
                  for p in (second / 'Python_results' / '1986-09-01').glob('1/*/*/concwat_1Lay.txt')) == [
        f'1/{h}/{c}/concwat_1Lay.txt' for h in (0, 1) for c in (1, 2, 3)]


def test_parallel_members_give_the_serial_results(tmp_path, installation):
    serial, parallel = make_job(tmp_path / 'serial'), make_job(tmp_path / 'parallel')
    assert run_job(serial, installation) == 0
    assert run_job(parallel, replace(installation, workers=4)) == 0
    assert outputs(parallel) == outputs(serial)


@pytest.mark.parametrize('change, message', [
    ({'settings': {'gsd': 1.3}}, 'unknown settings'),
    ({'settings': {'smoother_window_months': 0}}, 'smoother_window_months must be positive'),
    ({'settings': {'vertical_radius_m': 0}}, 'radii must be positive'),
    ({'settings': {'smoother_window_months': 3, 'end_date': '1986-07-15'},
      'measurements': 'Date,DegN,DegE,Value,Depth\n1986/07/15,41.5,29.5,1.2,10\n'}, 'there are none'),
    ({'settings': {'perturbed_copies': 2}}, 'needs perturbation_gsd and perturbation_radius_km'),
    ({'measurements': 'Date,DegN,DegE,Value,Depth\n1986/07/15,30.0,29.5,1.2,10\n'}, 'line 2: the point lies in no box'),
    ({'measurements': 'Date,DegN,DegE,Value,Depth\n1986/07/01,41.5,29.5,1.2,10\n'}, 'after start_date'),
    ({'measurements': 'Date,DegN,DegE,Value,Depth\n1986/07/15,41.5,29.5,0,10\n'}, 'positive'),
    ({'restart': ['1/0']}, 'model inputs without start states: [\'1/1\', \'2/0\', \'2/1\']'),
    ({'restart': ['1/0', '1/1', '2/0', '2/1'], 'settings': {'start_date': '1986-06-30'}},
     'the start states are at model time 1986.4986, start_date at 1986.4959'),
])
def test_input_errors_are_code_1(tmp_path, installation, change, message):
    root = make_job(tmp_path / 'job', **change.get('settings', {}),
                    **({'measurements': change['measurements']} if 'measurements' in change else {}))
    for member in change.get('restart', ()):                  # start states at 1986-07-01
        (root / 'Intermediate_Poseidons' / member).mkdir(parents=True)
        shutil.copy(DATA / 'Initconc.dat', root / 'Intermediate_Poseidons' / member)
    assert run_job(root, installation) == 1
    assert message in status(root)['message'] and (root / 'Python_results' / 'Python_end.txt').read_text() == '1\n'


def test_a_failed_member_publishes_nothing(tmp_path, installation):
    root = make_job(tmp_path / 'job')
    (root / 'Poseidon_parameters' / '2' / '0' / 'BLS' / 'fail').touch()
    assert run_job(root, replace(installation, workers=2)) == 2
    assert 'exit code 3' in status(root)['message']
    assert set(outputs(root)) == {'Python_end.txt', 'Python_status.json'}


def test_a_model_waiting_at_a_pause_is_stopped(tmp_path, installation):
    root = make_job(tmp_path / 'job')
    (root / 'Poseidon_parameters' / '1' / '1' / 'BLS' / 'pause').touch()
    assert run_job(root, replace(installation, workers=2)) == 2
    message = status(root)['message']
    assert message.startswith('RuntimeError: POSEIDON stopped at a PAUSE') and 'Error in time moments' in message


@pytest.mark.skipif(sys.platform == 'win32', reason='the stand-in executable is a shell script')
def test_command_line(tmp_path):
    poseidon = tmp_path / 'model' / 'poseidon'               # an executable in its model folder
    poseidon.parent.mkdir()
    poseidon.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}"\n')
    poseidon.chmod(0o755)
    root = make_job(tmp_path / 'job', members=MEMBERS[:2])
    assert main([str(root), '--poseidon', str(poseidon), '--workers', '2']) == 0
    assert status(root) == {'code': 0, 'message': 'completed'}
