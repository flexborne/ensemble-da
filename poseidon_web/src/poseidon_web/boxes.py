"""The model's Black Sea boxes: where a measurement lies, and the localization of the water state.

Box rectangles and centres are the box table of the validated experiment (boxes.csv); boxes 1, 2, 3 and 49 have
none, so no measurement is placed in them. Water layers end at the depths of the web system's layer table
(id_layer 1-4: 25, 100, 500, 2000 m); a box has only its own layers, and a deeper measurement goes to its lowest.
Localization: exp(-d / horizontal radius) between box centres, exp(-dz / vertical radius) between layer mid-depths,
exp(-dt / time radius) between times (the smoother), and boxes 1, 2, 3, 49 and 50 coupled to no other component;
the validated experiment's radii, the defaults, are 100 km, 100 m and 1 year. Perturbed copies of the members have
log-normal water states correlated the same way in space, over a radius of their own.
"""
from __future__ import annotations

from importlib.resources import files

import numpy as np

from ensemble_da import GaussianSampler, Localization, Observations, observation_covariance

LAYER_BOTTOMS = np.array([25.0, 100.0, 500.0, 2000.0])
DECOUPLED_BOXES = (1, 2, 3, 49, 50)
HORIZONTAL_RADIUS = 100e3
VERTICAL_RADIUS = 100.0
TIME_RADIUS = 365.25                    # days: the analysis times are days since start_date

BOXES = {int(r[0]): r[1:] for r in np.loadtxt(files(__package__) / 'boxes.csv', delimiter=',', skiprows=1)}
"""box -> (south, north, west, east, centre latitude, centre longitude), degrees."""


def boxes_at(lat, lon) -> list[int]:
    """The boxes whose rectangle holds a point, edges included (a point on an edge is in every box there)."""
    return [box for box, (s, n, w, e, _, _) in BOXES.items() if s <= lat <= n and w <= lon <= e]


def layer_at(depth) -> int:
    """1-based layer of a depth in metres: the first layer ending below it."""
    return int(np.searchsorted(LAYER_BOTTOMS, depth, side='right')) + 1


def observations(measurements, state, gsd) -> dict:
    """date -> Observations: the measurements averaged in each box and layer they lie in, with independent
    log-normal errors of geometric standard deviation `gsd` (log-space covariance (ln gsd)^2 I)."""
    groups = {}
    for m in measurements:
        layer = layer_at(m.depth)
        for box in boxes_at(m.lat, m.lon):
            component = state.index(box, min(layer, state.levels[box - 1]))
            groups.setdefault(m.date, {}).setdefault(component, []).append(m.value)
    return {day: Observations([np.mean(g[k]) for k in sorted(g)], sorted(g),
                              observation_covariance(np.log(gsd), n_obs=len(g)))
            for day, g in groups.items()}


def localization(levels, horizontal_radius=HORIZONTAL_RADIUS, vertical_radius=VERTICAL_RADIUS,
                 time_radius=TIME_RADIUS) -> Localization:
    """Localization of the water components of boxes with `levels` water layers each (radii in m, m and days)."""
    box = np.repeat(np.arange(1, len(levels) + 1), levels)
    layer = np.concatenate([np.arange(k) for k in levels])
    centre = np.array([BOXES[b][4:] if b in BOXES else (np.nan, np.nan) for b in box])
    mid_depth = (np.r_[0.0, LAYER_BOTTOMS[:-1]] + LAYER_BOTTOMS) / 2
    return Localization(horizontal=centre, vertical=mid_depth[layer], horizontal_radius=horizontal_radius,
                        vertical_radius=vertical_radius, time_radius=time_radius, metric='great_circle',
                        decoupled=np.isin(box, DECOUPLED_BOXES))


def perturbations(levels, gsd, radius) -> GaussianSampler:
    """Log-space perturbations of the water state: standard deviation ln(gsd), correlation exp(-d / radius) between
    box centres (m) and exp(-dz / 100 m) between layer mid-depths; the decoupled boxes' components independent."""
    return GaussianSampler.from_covariance(np.log(gsd) ** 2 * localization(levels, radius).matrix())
