import os
import shutil
from datetime import date

import numpy as np
import pytest
from conftest import DATA, make_job

from poseidon_web.boxes import BOXES, boxes_at, layer_at, localization, observations, perturbations
from poseidon_web.job import MONTH_DAYS, Measurement, read_job
from poseidon_web.model import (SERIES, Installation, installation, prepare, read_series, run, set_initial,
                                set_moments, shift_series)
from poseidon_web.state import read_state


def test_restart_file_round_trip_changes_only_the_water_values(tmp_path):
    state = read_state(DATA / 'Initconc.dat')
    assert state.values.size == sum(state.levels) == 161 and state.time == 1986.49863013699
    assert state.levels[:3] == (1, 1, 3) and state.index(3, 2) == 3 and state.components()[3] == (3, 2)
    values = state.values.copy()
    values[state.index(3, 2)] = 12.5
    state.write(tmp_path / 'Initconc.dat', values)
    written, original = ((path / 'Initconc.dat').read_bytes().splitlines(True) for path in (tmp_path, DATA))
    assert [k for k, (a, b) in enumerate(zip(written, original)) if a != b] == [8]          # the row of box 3
    assert written[8] == original[8].replace(b'6.500E-01', b'1.250E+01')
    assert read_state(DATA / 'lastconc.xls').time == 0.75
    with pytest.raises(ValueError, match='non-negative'):
        state.write(tmp_path / 'bad.dat', np.full(161, np.nan))


def test_measurements_go_to_their_boxes_and_layers():
    assert boxes_at(41.5, 29.5) == [4]
    assert boxes_at(42.0, 29.5) == [4, 7]                      # on the edge of two boxes: both
    assert boxes_at(0.0, 0.0) == []
    assert [layer_at(d) for d in (10, 25, 99, 125, 600, 3000)] == [1, 2, 2, 3, 4, 5]
    state = read_state(DATA / 'Initconc.dat')
    lat, lon = BOXES[44][4:]                                   # box 44 has one water layer
    day = date(1986, 7, 15)
    obs = observations([Measurement(day, 41.5, 29.5, 1.0, 10.0), Measurement(day, 41.5, 29.5, 3.0, 20.0),
                        Measurement(day, lat, lon, 5.0, 1500.0)], state, 1.3)[day]
    np.testing.assert_array_equal(obs.indices, [state.index(4, 1), state.index(44, 1)])
    np.testing.assert_array_equal(obs.values, [2.0, 5.0])
    np.testing.assert_allclose(obs.covariance, np.log(1.3) ** 2 * np.eye(2))


def test_localization_decouples_the_boundary_boxes():
    state = read_state(DATA / 'Initconc.dat')
    loc = localization(state.levels)
    box = np.repeat(np.arange(1, 51), state.levels)
    np.testing.assert_array_equal(loc.decoupled, np.isin(box, (1, 2, 3, 49, 50)))
    assert np.all(np.isfinite(loc.horizontal[~loc.decoupled]))
    rho = loc.matrix()
    assert np.all(np.isfinite(rho)) and np.allclose(np.diag(rho), 1)
    i, j = state.index(4, 1), state.index(5, 1)                # neighbouring centres, 2.25 degrees of longitude apart
    assert 0.1 < rho[i, j] < 0.2


def test_perturbations_are_log_normal_and_correlated_over_their_radius():
    state = read_state(DATA / 'Initconc.dat')
    E = perturbations(state.levels, 1.5, 300e3).sample(20000, rng=0)
    np.testing.assert_allclose(E.std(axis=1), np.log(1.5), rtol=0.05)
    i, j = state.index(4, 1), state.index(5, 1)                # centres 187 km apart: exp(-187 / 300)
    assert np.corrcoef(E[i], E[j])[0, 1] == pytest.approx(localization(state.levels, 300e3).matrix()[i, j], abs=0.03)
    assert abs(np.corrcoef(E[i], E[state.index(50, 1)])[0, 1]) < 0.03     # box 50 is decoupled


def test_assimilation_settings(tmp_path):
    default = read_job(make_job(tmp_path / 'default'))
    assert default.gsd == 1.3 and default.radii == (100e3, 100.0, 12 * MONTH_DAYS)       # the validated experiment
    job = read_job(make_job(tmp_path / 'set', measurement_error=0.05, horizontal_radius_km=500, vertical_radius_m=10,
                            time_radius_months=0.5))
    assert job.gsd == 1.05 and job.radii == (500e3, 10.0, 0.5 * MONTH_DAYS)


def test_measurement_dates_group_from_the_earliest_at_the_last(tmp_path):
    rows = ''.join(f'1986/{d},41.5,29.5,1.2,10\n' for d in ('07/15', '07/20', '07/22', '07/23', '08/20'))
    measurements = 'Date,DegN,DegE,Value,Depth\n' + rows
    dates = {g: [str(m.date) for m in read_job(make_job(tmp_path / str(g), measurements, **s)).measurements]
             for g, s in (('default', {}), (0, {'grouping_months': 0}), (1, {'grouping_months': 1}))}
    # 0.25 month (7.6 days): 07-20 and 07-22 lie within it of 07-15, 07-23 starts the next group
    assert dates['default'] == ['1986-07-22'] * 3 + ['1986-07-23', '1986-08-20']
    assert dates[0] == ['1986-07-15', '1986-07-20', '1986-07-22', '1986-07-23', '1986-08-20']
    assert dates[1] == ['1986-07-23'] * 4 + ['1986-08-20']             # 08-20 is 36 days after 07-15


def test_period_files(tmp_path):
    shutil.copy(DATA / 'release.dat', tmp_path)
    shutil.copy(DATA / 'proj.dat', tmp_path)
    release = tmp_path / 'release.dat'
    set_moments(release, [0.1, 0.25])
    lines = release.read_bytes().split(b'\r\n')
    assert lines[4:7] == [b'2\tNobs,\tquantity\tof\tobservation\tmoments\t', b'0.1',
                          b'0.25\t\tObserv(i),i=1,Nobs\t-\tobservation\tmoments:\t']
    set_moments(release, [0.25])
    assert release.read_bytes() == (DATA / 'release.dat').read_bytes()
    set_initial(tmp_path / 'proj.dat', False)
    assert b'\nFalse       Initial' in (tmp_path / 'proj.dat').read_bytes()
    set_initial(tmp_path / 'proj.dat', True)
    assert (tmp_path / 'proj.dat').read_bytes() == (DATA / 'proj.dat').read_bytes()


def test_release_series_from_the_start_of_a_run(tmp_path):
    source = DATA / 'rlriv1.dat'                     # steps from model time 0: 1986.6 years of 0, a year of 2, of 1
    shift_series(source, tmp_path / 'same.dat', 0.0)
    assert (tmp_path / 'same.dat').read_bytes() == source.read_bytes()
    shift_series(source, tmp_path / 'later.dat', 1986.95)
    lines = (tmp_path / 'later.dat').read_bytes().split(b'\r\n')
    assert lines[1].startswith(b'2\tNmsr') and lines[5:] == [b'0.65\t2', b'1\t1', b'']
    with pytest.raises(ValueError, match='ends before'):
        shift_series(source, tmp_path / 'after.dat', 1988.7)
    (tmp_path / 'two.dat').write_bytes(source.read_bytes().replace(b'1\tNboxriv', b'2\tNboxriv'))
    with pytest.raises(ValueError, match='one box'):
        shift_series(tmp_path / 'two.dat', tmp_path / 'after.dat', 1986.95)


def test_a_run_stopped_and_continued_equals_one_run(tmp_path, installation):
    inputs = make_job(tmp_path / 'job') / 'Poseidon_parameters' / '1' / '0'
    for name in ('whole', 'split'):
        prepare(installation, inputs, tmp_path / name)
    start = read_state(DATA / 'Initconc.dat')                  # model time 1986.4986; the release from 1986.6 on
    whole, _ = run(installation, tmp_path / 'whole', start, start.values, [1986.55, 1986.9])
    half, _ = run(installation, tmp_path / 'split', start, start.values, [1986.55])
    split, _ = run(installation, tmp_path / 'split', half, half.values, [1986.9])
    np.testing.assert_allclose(split.values, whole.values, rtol=1e-3)      # a restart file keeps 4 digits
    again, _ = run(installation, tmp_path / 'split', start, start.values, [1986.55])
    np.testing.assert_array_equal(again.values, half.values)               # every run shifts the series as given
    series = tmp_path / 'whole' / SERIES / 'rlriv1.dat'
    series.write_bytes(series.read_bytes().replace(b'\r\n1\t2\r\n1\t1', b'\r\n1\t0\r\n1\t0'))
    quiet, _ = run(installation, tmp_path / 'whole', start, start.values, [1986.55, 1986.9])
    assert not np.allclose(quiet.values, whole.values, rtol=1e-2)          # the release falls inside the run


def test_member_files_replace_the_models_files_in_any_letter_case_keeping_its_spelling(tmp_path):
    model, member, work = tmp_path / 'model', tmp_path / 'member', tmp_path / 'work'
    (model / 'bls').mkdir(parents=True)
    (member / 'BLS').mkdir(parents=True)
    for path, text in ((model / 'proj.dat', 'model'), (model / 'bls' / 'RELEASE.DAT', 'model'),
                       (model / 'modeles.dat', 'model'), (member / 'Proj.dat', 'member'),
                       (member / 'BLS' / 'release.dat', 'member'), (member / 'BLS' / 'kijBLSrp.dat', 'member')):
        path.write_text(text)
    prepare(Installation(model, ('true',)), member, work)
    assert {p.relative_to(work).as_posix(): p.read_text() for p in work.rglob('*') if p.is_file()} == {
        'proj.dat': 'member', 'bls/RELEASE.DAT': 'member', 'bls/kijBLSrp.dat': 'member', 'modeles.dat': 'model'}


@pytest.mark.skipif(os.name == 'nt', reason='wine is for other systems')
def test_installation_of_an_executable(tmp_path):
    windows, native = installation(tmp_path / 'Poseidon4.exe', workers=4), installation(tmp_path / 'poseidon')
    assert windows.model_dir == native.model_dir == tmp_path.resolve() and windows.workers == 4
    assert windows.command == ('wine', str(tmp_path.resolve() / 'Poseidon4.exe')) and windows.terminal
    assert native.command == (str(tmp_path.resolve() / 'poseidon'),) and not native.terminal


def test_result_rows_must_be_the_output_moments(tmp_path):
    path = tmp_path / 'concwat.txt'
    path.write_text(' # water\n time(yr) box1\n 0.1E+00 1.0\n 0.2E+00 2.0\n')
    header, rows = read_series(path, [0.1, 0.2])
    assert header == [' # water\n', ' time(yr) box1\n'] and rows == [' 0.1E+00 1.0\n', ' 0.2E+00 2.0\n']
    with pytest.raises(RuntimeError, match='expected'):
        read_series(path, [0.1, 0.3])
