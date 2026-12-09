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


def analysed_water(content):
    """date -> rows of an analysed_water.csv."""
    dates = {}
    for row in content.decode().splitlines()[1:]:
        dates.setdefault(row.split(',')[0], []).append(row)
    return dates


def test_calculation_publishes_results_restart_states_and_diagnostics(tmp_path, installation):
    root = make_job(tmp_path / 'job')
    assert run_job(root, installation) == 0
    results = root / 'Python_results'
    assert (results / 'Python_end.txt').read_text() == '0\n' and status(root)['code'] == 0
    lines = (results / '2' / '1' / 'concwat_1Lay.txt').read_text().splitlines()
    times = [float(line.split()[0]) for line in lines[2:]]
    # model time (rows keep 8 digits): 0.083 years after 1986-07-01 and after that, the measurement dates 07-15
    # and 08-20, the end 09-01
    assert times == pytest.approx([JUL15, START + 0.083, AUG20, START + 0.166, SEP01], abs=1e-4)
    assert {p.name for p in (results / '1' / '0').iterdir()} == {*RESULT_FILES, 'analysed_water.csv'}
    water = analysed_water((results / '1' / '0' / 'analysed_water.csv').read_bytes())
    assert list(water) == ['1986-07-15', '1986-08-20', '1986-09-01'] and all(len(r) == 161 for r in water.values())
    assert water['1986-07-15'][3].startswith('1986-07-15,3,2,')
    states = results / 'Intermediate_Poseidons'               # every analysis date and end_date
    assert sorted(p.name for p in states.iterdir()) == ['1986-07-15', '1986-08-20', '1986-09-01']
    for day, time in (('1986-07-15', JUL15), ('1986-08-20', AUG20), ('1986-09-01', SEP01)):
        state = read_state(states / day / '2' / '1' / 'Initconc.dat')
        assert state.time == pytest.approx(time, abs=1e-9)
        analysed = [float(row.split(',')[3]) for row in analysed_water(
            (results / '2' / '1' / 'analysed_water.csv').read_bytes())[day]]
        np.testing.assert_allclose(state.values, analysed, rtol=1e-3)     # a state file keeps 4 digits
    assert (results / 'crossdates.txt').read_text() == (
        'Date,ModelTime\n1986-07-15,1986.536986\n1986-08-20,1986.635616\n')    # 1986 + 196/365, 1986 + 232/365
    analyses = json.loads((results / 'analysis.json').read_text())
    assert [a['date'] for a in analyses] == ['1986-07-15', '1986-08-20']
    assert [a['n_obs'] for a in analyses] == [2, 1] and all(a['n_members'] == 4 for a in analyses)
    assert all(a['residual_rms'] < a['innovation_rms'] for a in analyses)
    assert not [p for p in root.iterdir() if p.name.startswith('.poseidon-web-')]


@pytest.mark.parametrize('start, month', [('1986-08-01', AUG01 + 0.083),  # end_date, or an analysis date
                                          ('1986-07-15', JUL15 + 0.083)])
def test_series_continues_from_the_states_of_a_date(tmp_path, installation, start, month):
    first = make_job(tmp_path / 'first', end_date='1986-08-01', measurements=MEASUREMENTS.rsplit('1986/08/20', 1)[0])
    assert run_job(first, installation) == 0
    second = make_job(tmp_path / 'second', start_date=start, end_date='1986-09-01',
                      measurements='Date,DegN,DegE,Value,Depth\n1986/08/20,41.5,31.0,1.1,50\n')
    shutil.copytree(first / 'Python_results' / 'Intermediate_Poseidons' / start, second / 'Intermediate_Poseidons')
    assert run_job(second, installation) == 0
    times = [float(line.split()[0]) for line in
             (second / 'Python_results' / '1' / '1' / 'concwat_1Lay.txt').read_text().splitlines()[2:]]
    assert times == pytest.approx(sorted([month, AUG20, SEP01]), abs=1e-4)


def test_a_first_calculation_starts_from_given_states_and_parts_them_into_copies(tmp_path, installation):
    root = make_job(tmp_path / 'job', members=MEMBERS[:2], end_date='1986-08-01', perturbed_copies=2,
                    perturbation_gsd=1.5, perturbation_radius_km=300,
                    measurements=MEASUREMENTS.rsplit('1986/08/20', 1)[0])
    for d, h in MEMBERS[:2]:                                   # initial states from the web system at start_date
        (root / 'Intermediate_Poseidons' / str(d) / str(h)).mkdir(parents=True)
        shutil.copy(DATA / 'Initconc.dat', root / 'Intermediate_Poseidons' / str(d) / str(h))
    assert run_job(root, installation) == 0
    results = root / 'Python_results'
    restarts = results / 'Intermediate_Poseidons' / '1986-08-01'
    assert sorted(p.parent.relative_to(restarts).as_posix() for p in restarts.rglob('Initconc.dat')) == [
        '1/0/1', '1/0/2', '1/1/1', '1/1/2']
    rows = (results / '1' / '1' / '2' / 'concwat_1Lay.txt').read_text().splitlines()[2:]
    assert [float(row.split()[0]) for row in rows] == pytest.approx([JUL15, START + 0.083, AUG01], abs=1e-4)


def test_the_article_smoother_analyses_each_date_with_its_window(tmp_path, installation):
    root = make_job(tmp_path / 'job', smoother_window_years=0.11)       # +/- 40.2 days
    assert run_job(root, installation) == 0
    results = root / 'Python_results'
    analyses = json.loads((results / 'analysis.json').read_text())
    # 08-20 lies 36 days after 07-15, end_date 12 days after 08-20; end_date is forecast, not analysed
    assert [(a['date'], a['window_times'], a['n_obs']) for a in analyses] == [
        ('1986-07-15', ['1986-07-15', '1986-08-20'], 3), ('1986-08-20', ['1986-07-15', '1986-08-20', '1986-09-01'], 3)]
    assert all(a['residual_rms'] < a['innovation_rms'] for a in analyses)
    times = [float(line.split()[0]) for line in (results / '2' / '1' / 'concwat_1Lay.txt').read_text().splitlines()[2:]]
    assert len(times) == 5 and times == sorted(times)       # the final run of each interval, once
    assert list(analysed_water((results / '2' / '1' / 'analysed_water.csv').read_bytes())) == [
        '1986-07-15', '1986-08-20', '1986-09-01']
    assert [line.split(',')[0] for line in (results / 'crossdates.txt').read_text().splitlines()[1:]] == [
        '1986-07-15', '1986-08-20']                          # end_date is forecast, not analysed


def test_perturbed_copies_part_at_the_first_measurement_date_and_continue_the_series(tmp_path, installation):
    copies = {'perturbed_copies': 3, 'perturbation_gsd': 1.5, 'perturbation_radius_km': 300}
    first = make_job(tmp_path / 'first', members=MEMBERS[:2], end_date='1986-08-01',
                     measurements=MEASUREMENTS.rsplit('1986/08/20', 1)[0], **copies)
    assert run_job(first, installation) == 0
    results = first / 'Python_results'
    rows = [(results / '1' / '0' / str(c) / 'concwat_1Lay.txt').read_text().splitlines()[2:] for c in (1, 2, 3)]
    # one run to the first measurement date (its row 07-15), then three: a month after 07-01, and 08-01
    assert rows[0][0] == rows[1][0] == rows[2][0] and len({r[1] for r in rows}) == 3
    second = make_job(tmp_path / 'second', members=MEMBERS[:2], start_date='1986-08-01', end_date='1986-09-01',
                      measurements='Date,DegN,DegE,Value,Depth\n1986/08/20,41.5,31.0,1.1,50\n')
    shutil.copytree(results / 'Intermediate_Poseidons' / '1986-08-01', second / 'Intermediate_Poseidons')
    assert run_job(second, installation) == 0                  # the copies go on as members, none made again
    assert sorted(p.relative_to(second / 'Python_results').as_posix()
                  for p in (second / 'Python_results').glob('1/*/*/concwat_1Lay.txt')) == [
        f'1/{h}/{c}/concwat_1Lay.txt' for h in (0, 1) for c in (1, 2, 3)]


def test_parallel_members_give_the_serial_results(tmp_path, installation):
    serial, parallel = make_job(tmp_path / 'serial'), make_job(tmp_path / 'parallel')
    assert run_job(serial, installation) == 0
    assert run_job(parallel, replace(installation, workers=4)) == 0
    assert outputs(parallel) == outputs(serial)


@pytest.mark.parametrize('change, message', [
    ({'settings': {'gsd': 1.3}}, 'unknown settings'),
    ({'settings': {'smoother_window_years': 0}}, 'smoother_window_years must be positive'),
    ({'settings': {'vertical_radius_m': 0}}, 'radii must be positive'),
    ({'settings': {'smoother_window_years': 0.25, 'end_date': '1986-07-15'},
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


def test_command_line(tmp_path):
    poseidon = tmp_path / 'model' / 'poseidon'               # an executable in its model folder
    poseidon.parent.mkdir()
    poseidon.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}"\n')
    poseidon.chmod(0o755)
    root = make_job(tmp_path / 'job', members=MEMBERS[:2])
    assert main([str(root), '--poseidon', str(poseidon), '--workers', '2']) == 0
    assert status(root) == {'code': 0, 'message': 'completed'}
