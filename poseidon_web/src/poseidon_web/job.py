"""The communication folder of one calculation (one nuclide), as the web system prepares it.

    Poseidon_parameters/<deposition>/<hydrology>/Proj.dat, BLS/     one ensemble member each
    Intermediate_Poseidons/<deposition>/<hydrology>/Initconc.dat    restart states of a series, with Restart.json
    General_parameters/General_parameters.dat                       settings, a JSON object
    General_parameters/Measurements.dat                             Date,DegN,DegE,Value and Depth or LayerId

Settings: start_date and end_date (YYYY-MM-DD or YYYY/MM/DD); measurement_gsd, the geometric standard deviation
of a measurement error (default 1.3, as in the validated experiment); output_step_days, model output between the
measurement dates; seed of the random perturbations; smoother_window_years, the half-width of the symmetric
observation window of the smoother (0.25 in the article; without it: the filter); perturbed_copies of every member (default 1: the
members as given), with perturbation_gsd and perturbation_radius_km of their water states. Without restart states the calculation
starts from the model's own initial state at start_date (model time 0); with them, from those states at
start_date, which must be the date in their Restart.json. Measurements lie after start_date, up to end_date.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .boxes import boxes_at
from .state import WaterState, read_state

SETTINGS = {'start_date', 'end_date', 'measurement_gsd', 'output_step_days', 'seed', 'smoother_window_years',
            'perturbed_copies', 'perturbation_gsd', 'perturbation_radius_km'}


@dataclass(frozen=True)
class Measurement:
    date: date
    lat: float
    lon: float
    value: float
    depth: float | None
    layer: int | None


@dataclass(frozen=True)
class Job:
    root: Path
    start: date
    end: date
    origin: date                              # model time 0: start_date of the series' first calculation
    gsd: float
    output_step: int | None                   # days
    seed: int | None
    window: float | None                      # smoother: half-width of the observation window (years); None: filter
    copies: int                               # perturbed copies of every member of the web system
    perturbation: tuple[float, float] | None  # (gsd, correlation radius in m) of the copies' water states
    members: tuple[str, ...]                  # '<deposition>/<hydrology>[/<copy>]', in numeric order
    sources: tuple[Path, ...]                 # the Poseidon_parameters folder of each member
    starts: tuple[WaterState | None, ...]     # restart state of each member, or None: the model's own
    measurements: tuple[Measurement, ...]


def read_date(text) -> date:
    return date.fromisoformat(text.replace('/', '-'))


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
    window = None if settings.get('smoother_window_years') is None else float(settings['smoother_window_years'])
    copies = int(settings.get('perturbed_copies', 1))
    if window is not None and not window > 0 or copies < 1:
        raise ValueError('smoother_window_years must be positive and perturbed_copies at least 1')
    perturbation = None
    if copies > 1:
        if not {'perturbation_gsd', 'perturbation_radius_km'} <= settings.keys():
            raise ValueError('perturbed_copies needs perturbation_gsd and perturbation_radius_km')
        perturbation = float(settings['perturbation_gsd']), float(settings['perturbation_radius_km']) * 1e3
    sources = _members(root / 'Poseidon_parameters')
    members = tuple(m.relative_to(root / 'Poseidon_parameters').as_posix() for m in sources)
    if copies > 1:
        members = tuple(f'{m}/{c}' for m in members for c in range(1, copies + 1))
        sources = tuple(s for s in sources for _ in range(copies))
    origin, starts = _restart(root / 'Intermediate_Poseidons', start, members)
    measurements = _measurements(general / 'Measurements.dat')
    outside = [m.date for m in measurements if not start < m.date <= end]
    if outside:
        raise ValueError(f'measurements must lie after start_date, up to end_date (got {outside[0]})')
    if window is not None and not any(m.date < end for m in measurements):
        raise ValueError('the smoother analyses the measurement dates before end_date, and there are none')
    step, seed = (None if settings.get(k) is None else int(settings[k]) for k in ('output_step_days', 'seed'))
    if step is not None and step < 1:
        raise ValueError('output_step_days must be a positive number of days')
    return Job(root, start, end, origin, float(settings.get('measurement_gsd', 1.3)), step, seed, window,
               copies, perturbation, members, sources, starts, measurements)


def _members(folder):
    """The member folders <deposition>/<hydrology>, in numeric order."""
    def numbered(path):
        return sorted((p for p in path.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    members = tuple(h for d in numbered(folder) for h in numbered(d))
    missing = [m.relative_to(folder).as_posix() for m in members
               if not ((m / 'BLS').is_dir() and any(p.name.lower() == 'proj.dat' for p in m.iterdir()))]
    if not members or missing:
        raise ValueError(f'{folder} needs <deposition>/<hydrology> folders with Proj.dat and BLS (bad: {missing})')
    return members


def _restart(folder, start, members):
    """(model time origin, restart state per member): from Restart.json and the Initconc.dat files, or none."""
    if not (folder / 'Restart.json').is_file():
        if folder.is_dir() and any(p.is_file() for p in folder.rglob('*')):
            raise ValueError(f'{folder} has restart files but no Restart.json')
        return start, (None,) * len(members)
    info = json.loads((folder / 'Restart.json').read_text(encoding='utf-8'))
    if read_date(info['date']) != start or tuple(info['members']) != members:
        raise ValueError(f'the restart states are for {info["date"]} and members {info["members"]}; '
                         f'start_date is {start} and the members are {list(members)}')
    origin = read_date(info['origin'])
    starts = tuple(read_state(folder / m / 'Initconc.dat') for m in members)
    expected = (start - origin).days / 365.25
    late = [m for m, s in zip(members, starts) if abs(s.time - expected) > 1e-6]
    if late:
        raise ValueError(f'restart states of {late} are not at model time {expected} ({start})')
    return origin, starts


def _measurements(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        rows = csv.DictReader(file)
        if not {'Date', 'DegN', 'DegE', 'Value'} <= set(rows.fieldnames or ()) or \
                not {'Depth', 'LayerId'} & set(rows.fieldnames):
            raise ValueError(f'{path.name} needs the columns Date,DegN,DegE,Value and Depth or LayerId')
        result = []
        for row in rows:
            try:
                m = Measurement(read_date(row['Date']), float(row['DegN']), float(row['DegE']), float(row['Value']),
                                float(row['Depth']) if row.get('Depth') else None,
                                int(row['LayerId']) if row.get('LayerId') else None)
                if not m.value > 0:
                    raise ValueError('the value must be positive (log-normal errors)')
                if m.depth is None and m.layer is None:
                    raise ValueError('needs a Depth or a LayerId')
                if not boxes_at(m.lat, m.lon):
                    raise ValueError('the point lies in no box of the model')
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{path.name} line {rows.line_num}: {exc}') from exc
            result.append(m)
    return tuple(result)
