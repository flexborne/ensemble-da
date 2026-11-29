"""Distance-based localization factors."""
from __future__ import annotations

import numpy as np
import pytest

from ensemble_da import Localization, great_circle_distance


def test_horizontal_factors_decay_exponentially():
    x = np.array([[0.0], [0.1], [0.3]])
    rho = Localization(horizontal=x, horizontal_radius=0.1).matrix()
    assert np.allclose(rho, rho.T) and np.allclose(np.diag(rho), 1.0)
    assert rho[0, 1] == pytest.approx(np.exp(-1.0)) and rho[0, 2] == pytest.approx(np.exp(-3.0))


def test_great_circle_distance_of_one_degree_of_latitude():
    d = great_circle_distance([[45.0, 30.0]], [[46.0, 30.0]])
    assert d[0, 0] == pytest.approx(2 * np.pi * 6_371_000.0 / 360.0, rel=1e-12)


def test_vertical_and_temporal_factors_multiply():
    loc = Localization(horizontal=np.zeros((2, 1)), vertical=np.array([0.0, 50.0]),
                       horizontal_radius=1.0, vertical_radius=100.0, time_radius=2.0)
    rho = loc.matrix(times=[0.0, 1.0])
    assert rho[0, 1] == pytest.approx(np.exp(-0.5) * np.exp(-0.5))


def test_window_rows_repeat_components_at_different_times():
    loc = Localization(horizontal=np.array([[0.0], [1.0]]), horizontal_radius=1.0, time_radius=0.5)
    rho = loc.matrix(components=[0, 0, 1], times=[0.0, 0.25, 0.25])
    assert rho[0, 1] == pytest.approx(np.exp(-0.5))           # same place, 0.25 apart in time
    assert rho[1, 2] == pytest.approx(np.exp(-1.0))           # same time, unit distance


def test_decoupled_components_keep_only_their_variance():
    loc = Localization(horizontal=np.array([[0.0], [np.nan], [0.0]]), horizontal_radius=1.0, time_radius=1.0,
                       decoupled=np.array([False, True, False]))         # component 1 has no position
    rho = loc.matrix(components=[0, 1, 1, 2], times=[0, 0, 1, 1])
    assert np.allclose(rho[[1, 2], :][:, [0, 3]], 0.0)        # no covariance with other components
    assert rho[1, 2] == 0.0 and rho[1, 1] == rho[2, 2] == 1.0  # nor with itself at another time
    assert rho[0, 3] > 0


@pytest.mark.parametrize('kwargs', [{'metric': 'manhattan'}, {'horizontal_radius': 0.0},
                                    {'time_radius': float('nan')},
                                    {'horizontal': np.zeros((3, 1)), 'decoupled': np.zeros(4, dtype=bool)}])
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Localization(**kwargs)


def test_components_required_without_coordinates():
    with pytest.raises(ValueError, match='components'):
        Localization(time_radius=1.0).matrix()


def test_block_is_a_slice_of_the_full_matrix():
    rng = np.random.default_rng(2)
    loc = Localization(horizontal=rng.uniform(0, 5, (6, 2)), vertical=rng.uniform(0, 3, 6), horizontal_radius=2.0,
                       vertical_radius=1.5, time_radius=0.7, decoupled=np.array([0, 1, 0, 0, 0, 1], dtype=bool))
    comps, times = np.tile(np.arange(6), 3), np.repeat([0.0, 0.5, 1.2], 6)
    full = loc.matrix(comps, times)
    rows, cols = np.arange(6, 18), np.array([12, 13, 17, 3])           # rectangular, across times
    assert np.array_equal(loc.block(comps[rows], comps[cols], times[rows], times[cols]), full[np.ix_(rows, cols)])
    assert np.array_equal(loc.block(np.arange(6), np.arange(6)), loc.matrix())   # no times: no time factor


def test_decoupled_component_keeps_repeated_observations_at_one_time():
    loc = Localization(horizontal=np.arange(3.0)[:, None], horizontal_radius=1.0,
                       decoupled=np.array([0, 1, 0], dtype=bool))
    rho = loc.block([1, 1, 2], [1, 1, 2], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert np.array_equal(rho[:2, :2], np.ones((2, 2))) and np.array_equal(rho[:2, 2], [0.0, 0.0])
    assert loc.block([1], [1], [0.0], [0.5])[0, 0] == 0.0               # the same component at another time


def test_untimed_matrix_keeps_decoupled_repeats_apart():
    """Repeated components without times are rows of other window times: a decoupled one keeps only
    its own variance (the behaviour of matrix() before rectangular blocks)."""
    loc = Localization(horizontal=np.arange(3.0)[:, None], horizontal_radius=1.0,
                       decoupled=np.array([1, 0, 0], dtype=bool))
    rho = loc.matrix([0, 1, 0, 2])
    assert rho[0, 2] == 0.0 and rho[0, 0] == rho[2, 2] == 1.0
