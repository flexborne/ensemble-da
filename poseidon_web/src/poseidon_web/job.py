"""The communication folder of one calculation (one nuclide), as the web system prepares it.

    Poseidon_parameters/<deposition>/<hydrology>/Proj.dat, BLS/     the model inputs of each ensemble member
    Intermediate_Poseidons/<member>/Initconc.dat                    start states, if any (other files ignored)
    General_parameters/General_parameters.dat                       settings, a JSON object
    General_parameters/Measurements.dat                             Date,DegN,DegE,Value,Depth

Model time is POSEIDON Web's: calendar years, counted as in model_time. Every calculation starts the same way, a
series' first one and its continuations alike. With start states, each member starts from its Initconc.dat at
start_date, whose time stamp is the model time then, and the ensemble is the members of those states
(<deposition>/<hydrology>, or the copies <deposition>/<hydrology>/<copy> an earlier calculation made). Without
start states every member of Poseidon_parameters starts from the model's own initial state at model time 0, as a
calculation of the web system does. The release series of the model inputs (BLS/rlprec<N>.dat, rlriv<N>.dat,
rloth<N>.dat) begin at model time 0, as the web system writes them.

Settings: start_date and end_date (YYYY-MM-DD or YYYY/MM/DD); measurement_error, the relative error of a
measurement, its log-normal geometric standard deviation being 1 + measurement_error (default 0.3: 1.3, as in the
validated experiment); horizontal_radius_km, vertical_radius_m and time_radius_months of the localization
(default 100 km, 100 m, 12 months, as in the validated experiment); seed of the random perturbations;
smoother_window_months, the half-width of the symmetric observation window of the smoother, delta of the web form
(3 in the article; without it: the filter); grouping_months (default 0.25): from the earliest measurement date
not yet grouped, every date within that many months of it is one analysis date, the group's last;
perturbed_copies (default 1), with perturbation_gsd and perturbation_radius_km: every
member parts into that many copies in this calculation. Measurements lie after start_date, up to end_date.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from .boxes import boxes_at
from .state import WaterState, read_state

SETTINGS = {'start_date', 'end_date', 'measurement_error', 'horizontal_radius_km', 'vertical_radius_m',
            'time_radius_months', 'seed', 'smoother_window_months', 'grouping_months', 'perturbed_copies', 'perturbation_gsd',
            'perturbation_radius_km'}
MONTH_DAYS = 365.25 / 12                  # the analysis times are days since start_date; a month of the settings


@dataclass(frozen=True)
class Measurement:
    date: date                                # the analysis date of its group
    lat: float
    lon: float
    value: float
    depth: float                              # metres


@dataclass(frozen=True)
class Job:
    root: Path
    start: date
    end: date
    start_time: float                         # model time at start_date: the start states' stamp, or model_time
    gsd: float                                # geometric standard deviation of a measurement: 1 + measurement_error
    radii: tuple[float, float, float]         # localization radii: horizontal (m), vertical (m), time (days)
    seed: int | None
    window: float | None                      # smoother: half-width of the observation window (days); None: filter
    copies: int                               # copies every member parts into in this calculation
    perturbation: tuple[float, float] | None  # (gsd, correlation radius in m) of the copies' water states
    members: tuple[str, ...]                  # '<deposition>/<hydrology>[/<copy>]', in numeric order
    sources: tuple[Path, ...]                 # the Poseidon_parameters folder of each member
    starts: tuple[WaterState | None, ...]     # start state of each member, or None: the model's own
    measurements: tuple[Measurement, ...]


def read_date(text) -> date:
    return date.fromisoformat(text.replace('/', '-'))


def model_time(day: date) -> float:
    """The model time at the start of a day as POSEIDON Web counts it: the year plus the day of the year (1 on
    1 January) over 365."""
    return day.year + day.timetuple().tm_yday / 365


def read_job(root) -> Job:
    """The calculation in a communication folder; ValueError, KeyError or OSError describe what is wrong."""
    root = Path(root)
    general = root / 'General_parameters'
    settings = json.loads((general / 'General_parameters.dat').read_text(encoding='utf-8-sig'))
    unknown = settings.keys() - SETTINGS
    if unknown:
        raise ValueError(f'unknown settings {sorted(unknown)}; known: {sorted(SETTINGS)}')
    start, end = read_date(settings['start_date']), read_date(settings['end_date'])
    if not start < end:
        raise ValueError('end_date must be after start_date')
    window = (None if settings.get('smoother_window_months') is None
              else float(settings['smoother_window_months']) * MONTH_DAYS)
    copies = int(settings.get('perturbed_copies', 1))
    if window is not None and not window > 0 or copies < 1:
        raise ValueError('smoother_window_months must be positive and perturbed_copies at least 1')
    perturbation = None
    if copies > 1:
        if not {'perturbation_gsd', 'perturbation_radius_km'} <= settings.keys():
            raise ValueError('perturbed_copies needs perturbation_gsd and perturbation_radius_km')
        perturbation = float(settings['perturbation_gsd']), float(settings['perturbation_radius_km']) * 1e3
    inputs = _inputs(root / 'Poseidon_parameters')
    members, starts, stamp = _starts(root / 'Intermediate_Poseidons', inputs)
    start_time = model_time(start) if stamp is None else stamp
    if abs(start_time - model_time(start)) > 0.5 / 365:
        raise ValueError(f'the start states are at model time {stamp:.4f}, start_date at {model_time(start):.4f}')
    sources = tuple(inputs[_input(m)] for m in members)
    if copies > 1:
        members = tuple(f'{m}/{c}' for m in members for c in range(1, copies + 1))
        sources, starts = (tuple(x for x in xs for _ in range(copies)) for xs in (sources, starts))
    measurements = _measurements(general / 'Measurements.dat')
    outside = [m.date for m in measurements if not start < m.date <= end]
    if outside:
        raise ValueError(f'measurements must lie after start_date, up to end_date (got {outside[0]})')
    grouping = float(settings.get('grouping_months', 0.25))
    if grouping < 0:
        raise ValueError('grouping_months must not be negative')
    measurements = group(measurements, grouping * MONTH_DAYS)
    if window is not None and not any(m.date < end for m in measurements):
        raise ValueError('the smoother analyses the measurement dates before end_date, and there are none')
    error = float(settings.get('measurement_error', 0.3))
    radii = (float(settings.get('horizontal_radius_km', 100)) * 1e3, float(settings.get('vertical_radius_m', 100)),
             float(settings.get('time_radius_months', 12)) * MONTH_DAYS)
    if not error > 0 or not min(radii) > 0:
        raise ValueError('measurement_error and the localization radii must be positive')
    seed = None if settings.get('seed') is None else int(settings['seed'])
    return Job(root, start, end, start_time, 1 + error, radii, seed, window, copies, perturbation, members, sources,
               starts, measurements)


def group(measurements, days) -> tuple:
    """The measurements with the analysis date of their group: from the earliest date not yet grouped, every date
    within `days` of it, at the group's last date, so that the state at an analysis date takes in no measurement
    after it (a continuation from that date relies on this)."""
    groups = []
    for day in sorted({m.date for m in measurements}):
        if groups and (day - groups[-1][0]).days <= days:
            groups[-1].append(day)
        else:
            groups.append([day])
    last = {day: g[-1] for g in groups for day in g}
    return tuple(replace(m, date=last[m.date]) for m in measurements)


def _input(member) -> str:
    """The model inputs of a member: its <deposition>/<hydrology>."""
    return '/'.join(member.split('/')[:2])


def _numeric(member):
    return [int(part) for part in member.split('/')]


def _inputs(folder) -> dict:
    """'<deposition>/<hydrology>' -> its folder, in numeric order."""
    def numbered(path):
        return sorted((p for p in path.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    inputs = {h.relative_to(folder).as_posix(): h for d in numbered(folder) for h in numbered(d)}
    bad = [m for m, path in inputs.items()
           if not ((path / 'BLS').is_dir() and any(p.name.lower() == 'proj.dat' for p in path.iterdir()))]
    if not inputs or bad:
        raise ValueError(f'{folder} needs <deposition>/<hydrology> folders with Proj.dat and BLS (bad: {bad})')
    return inputs


def _starts(folder, inputs):
    """(members, start state of each or None, their model time or None) from the Initconc.dat files in `folder`."""
    files = [p for p in folder.rglob('*') if p.is_file()] if folder.is_dir() else []
    states = {p.parent.relative_to(folder).as_posix(): p for p in files if p.name.lower() == 'initconc.dat'}
    if not states:
        if files:
            raise ValueError(f'{folder} has files but no Initconc.dat start states')
        return tuple(inputs), (None,) * len(inputs), None
    members = tuple(sorted(states, key=_numeric))
    unknown = [m for m in members if _input(m) not in inputs]
    missing = [m for m in inputs if not any(_input(s) == m for s in members)]
    if unknown or missing:
        raise ValueError(f'start states without model inputs: {unknown}; model inputs without start states: {missing}')
    starts = tuple(read_state(states[m]) for m in members)
    if max(s.time for s in starts) - min(s.time for s in starts) > 1e-6:
        raise ValueError(f'the start states are at different model times: {sorted({s.time for s in starts})}')
    return members, starts, starts[0].time


def _measurements(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        rows = csv.DictReader(file)
        if not {'Date', 'DegN', 'DegE', 'Value', 'Depth'} <= set(rows.fieldnames or ()):
            raise ValueError(f'{path.name} needs the columns Date,DegN,DegE,Value,Depth')
        result = []
        for row in rows:
            try:
                m = Measurement(read_date(row['Date']), float(row['DegN']), float(row['DegE']), float(row['Value']),
                                float(row['Depth']))
                if not m.value > 0:
                    raise ValueError('the value must be positive (log-normal errors)')
                if not boxes_at(m.lat, m.lon):
                    raise ValueError('the point lies in no box of the model')
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{path.name} line {rows.line_num}: {exc}') from exc
            result.append(m)
    return tuple(result)
