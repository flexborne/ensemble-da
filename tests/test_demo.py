"""The canonical twin experiment reproduces its documented behaviour, over several seeds."""
from __future__ import annotations

import pytest

import demo_transport_1d as demo


@pytest.fixture(scope='module')
def summary():
    return demo.summarize(range(1, 11))


def _all_below(s, median):
    return s['below_1'] == s['seeds'] and s['median'] < median


def test_filter_forecasts_beat_the_free_run(summary):
    assert _all_below(summary['filter forecast / free run'], 0.4)


def test_analyses_beat_their_forecasts(summary):
    assert _all_below(summary['filter analysis / filter forecast'], 0.8)


def test_observations_correct_the_time_correlated_velocity_error(summary):
    assert _all_below(summary['velocity error: filter / free run'], 0.5)


def test_smoothing_improves_the_retrospective_estimate(summary):
    s = summary['smoothed / filter analysis (retrospective)']
    assert s['median'] < 0.95 and s['below_1'] >= 8
