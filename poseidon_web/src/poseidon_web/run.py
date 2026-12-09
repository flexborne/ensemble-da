"""One calculation of the web system: the ensemble Kalman filter, or the smoother of symmetric observation windows,
over the POSEIDON members of a folder.

    poseidon-web <communication folder> --poseidon <executable> [--workers N]

Every member runs from its start state (or the model's own initial state) to the first measurement date, where
with perturbed_copies it parts into its copies. Then (ensemble_da in log space; measurements averaged in each box
and layer; the localization radii of the settings):
    filter    run_sequential: at each measurement date the water states of all members are analysed, and every
              member continues from its own analysis;
    smoother  run_cycle(mode='smoother'), the scheme of the article: each measurement date before end_date is
              analysed with the measurements within +/- smoother_window_years (the full state at that date, the
              measured components at the others), every member continues from that analysis, and end_date is
              forecast.
The members of a forecast run in parallel (installation.workers).

Python_results gets, only when the whole calculation succeeded:
    <member>/<result files>           the model's rows over the whole period, from the final run of each interval:
                                      every MONTH from start_date as in the web system's own calculations, at
                                      the measurement dates (the forecast before the analysis) and at end_date
    <member>/analysed_water.csv       the analysed water states at the measurement dates and the state at
                                      end_date
    Intermediate_Poseidons/<date>/    the states of all members at every measurement date (after its analysis)
                                      and at end_date: a later calculation of the series takes one date's folder
                                      as its Intermediate_Poseidons and that date as its start_date
    crossdates.txt                    the analysis dates: Date,ModelTime
    analysis.json                     diagnostics of every analysis
then Python_status.json and, last, Python_end.txt with the code (0 done, 1 input error, 2 run error), which is
also the exit code.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ensemble_da import generate_ensemble, member_forecast, run_cycle, run_sequential

from . import boxes, model
from .job import model_time, read_job

MONTH = 0.083           # model years between output moments, as the web system writes them
YEAR_DAYS = 365.25      # analysis time: days since start_date; the smoother window: years of this length
END, STATUS = 'Python_end.txt', 'Python_status.json'


def run_job(directory, installation) -> int:
    """Run the calculation in a communication folder; returns the completion code."""
    root = Path(directory).resolve()
    output = root / 'Python_results'
    output.mkdir(exist_ok=True)
    for name in (END, STATUS):
        (output / name).unlink(missing_ok=True)
    with TemporaryDirectory(prefix='.poseidon-web-', dir=root) as temp:
        try:
            job = read_job(root)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            code, message = 1, f'{type(exc).__name__}: {exc}'
        else:
            try:
                calculate(job, installation, Path(temp, 'results'), Path(temp, 'work'))
                for path in sorted(Path(temp, 'results').rglob('*')):
                    if path.is_file():
                        target = output / path.relative_to(Path(temp, 'results'))
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(path, target)
                code, message = 0, 'completed'
            except Exception as exc:
                code, message = 2, f'{type(exc).__name__}: {exc}'
    for name, text in ((STATUS, json.dumps({'code': code, 'message': message})), (END, f'{code}\n')):
        (output / f'{name}.tmp').write_text(text, encoding='utf-8')
        os.replace(output / f'{name}.tmp', output / name)        # each file appears whole; the end marker last
    return code


def calculate(job, installation, stage, work) -> None:
    """The calculation, its outputs written to `stage`; members run in `work`."""
    def days(day):
        return float((day - job.start).days)

    members = job.members
    for m, source in zip(members, job.sources):
        model.prepare(installation, source, work / m)
    dates = sorted({m.date for m in job.measurements} | {job.end})
    times = [days(d) for d in dates]
    clock = {0.0: job.start_time, **{t: model_time(d) for t, d in zip(times, dates)}}    # day -> model time
    months = int((clock[times[-1]] - job.start_time) / MONTH)
    moments = sorted({*(clock[t] for t in times), *(job.start_time + k * MONTH for k in range(1, months + 1))})
    restarts = {0.0: list(job.starts)}                    # day -> every member's restart state at that day
    runs = [{} for _ in members]                           # member -> {day: result rows of its last run to it}

    def step(i, x, t_from, t_to):
        """Member i from day t_from, with water x (or from the model's own initial state), to day t_to."""
        end, rows = model.run(installation, work / members[i], restarts[t_from][i], x,
                              [m for m in moments if clock[t_from] < m <= clock[t_to]])
        restarts.setdefault(t_to, [None] * len(members))[i] = end
        runs[i][t_to] = rows
        return end.values

    rng = np.random.default_rng(job.seed)
    forecast = member_forecast(step, installation.workers)
    own = job.starts[0] is None                            # no start states: the model's own initial state
    first = forecast(np.empty((0, len(members))) if own else np.column_stack([s.values for s in job.starts]),
                     0.0, times[0])
    state = restarts[times[0]][0]
    if job.copies > 1:                                     # the copies of each member part here
        sampler = boxes.perturbations(state.levels, *job.perturbation)
        first = np.column_stack([generate_ensemble(first[:, i], job.copies, sampler=sampler, transform='log',
                                                   rng=rng) for i in range(0, len(members), job.copies)])
    observations = {days(d): o for d, o in boxes.observations(job.measurements, state, job.gsd).items()}
    settings = {'localization': boxes.localization(state.levels, *job.radii), 'transform': 'log', 'rng': rng}
    date_of = {t: d.isoformat() for t, d in zip(times, dates)}
    if job.window is None:
        result = run_sequential(forecast, first, times, observations, **settings)
        analysed, diagnostics = result.filtered, result.diagnostics
    else:
        result = run_cycle(forecast, first, times, observations, mode='smoother', window=job.window * YEAR_DAYS,
                           **settings)
        analysed = {**result.analyses, times[-1]: result.forecasts[times[-1]]}
        diagnostics = {s['time']: {**s['diagnostics'], 'window_times': sorted(date_of[w] for w in s['window'])}
                       for s in result.steps if s['step'] == 'analyze'}

    restart = stage / 'Intermediate_Poseidons'
    for i, m in enumerate(members):
        for t in times:                                    # every measurement date and end_date
            (restart / date_of[t] / m).mkdir(parents=True)
            restarts[t][i].write(restart / date_of[t] / m / 'Initconc.dat', analysed[t][:, i])
        (stage / m).mkdir(parents=True)
        final = [runs[i][t] for t in sorted(runs[i])]
        for name in installation.result_files:
            rows = [row for files in final for row in files[name][1]]
            (stage / m / name).write_text(''.join(final[0][name][0] + rows), encoding='latin-1')
        (stage / m / 'analysed_water.csv').write_text('Date,Box,LayerId,Value\n' + ''.join(
            f'{date_of[t]},{box},{layer},{value:.7g}\n'
            for t in times for (box, layer), value in zip(state.components(), analysed[t][:, i])), encoding='utf-8')
    (stage / 'crossdates.txt').write_text('Date,ModelTime\n' + ''.join(
        f'{date_of[t]},{clock[t]:.10g}\n' for t in sorted(diagnostics)), encoding='utf-8')
    (stage / 'analysis.json').write_text(json.dumps([{'date': date_of[t], **d} for t, d in diagnostics.items()],
                                                    indent=1), encoding='utf-8')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='poseidon-web', description='POSEIDON Web calculation with ensemble '
                                     'data assimilation')
    parser.add_argument('directory', type=Path, help='communication folder of the calculation')
    parser.add_argument('--poseidon', type=Path, required=True,
                        help='the POSEIDON executable in its model folder (a Windows build, .exe, runs under wine)')
    parser.add_argument('--workers', type=int, default=1, help='ensemble members run at the same time (default 1)')
    args = parser.parse_args(argv)
    return run_job(args.directory, model.installation(args.poseidon, args.workers))
