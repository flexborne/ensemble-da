"""Twin experiment, the whole cycle: error model -> generated ensemble -> forecasts with a time-correlated
model error -> filter and fixed-lag smoother -> errors against a known truth. No external data.

Model: periodic 1-D advection-diffusion (examples/transport1d.py, n = 200 cells) with velocity
u = U0 + q(t); the velocity error q is an AR(1) process (std Q_STD, correlation time TAU).
Prior: log c ~ N(0, B), B a Gaussian correlation on the periodic grid (GaussianSampler.from_grid).
Truth: one draw of that prior and its own path of q. Ensemble: N_MEMBERS draws (generate_ensemble)
and q ~ N(0, Q_STD^2). Observations of the truth at every 4th cell (p = 50) carry multiplicative
log-normal errors, at every time. The analysed state is z = [log c; q] (an augmented state, so the
observations also correct the velocity error). q has no position, and treating it as correlated with
every cell while the field is localized would make the localization matrix indefinite, so the run uses
the full ensemble covariance and a larger ensemble. Truth, ensemble, model errors, observations and
assimilation use independent random streams.

    python examples/demo_transport_1d.py [--seed 1] [--seeds 20] [--json out.json] [--plot out.png]

Two runs of run_sequential: a free run (no observations) and one assimilation run with lag LAG, which
gives the forecasts, the filtered states and the smoothed states. Forecasts start from filtered states,
so they are true forecasts; smoothed states are retrospective estimates that also use the observations
up to LAG later. Scores cover the times with a forecast and the full lag. The earlier symmetric-window
experiment of the article is commit 123e762.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transport1d import Transport1D  # noqa: E402

from ensemble_da import (GaussianSampler, Localization, Observations, ar1_step, generate_ensemble,  # noqa: E402
                         observation_covariance, run_sequential)

N_CELLS, N_MEMBERS = 200, 100
LOG_STD, CORR_LENGTH = 0.5, 0.04                  # prior of log c: std and Gaussian correlation length
U0, Q_STD, TAU = 0.2, 0.03, 0.5                   # velocity, its AR(1) error: std and correlation time
OBS_EVERY, OBS_LOG_STD = 4, 0.10                  # observation network; log-space error (GSD = e^0.1)
LAG = 0.5
TIMES = np.linspace(0.0, 2.0, 9)                  # every 0.25
SCORED = [float(t) for t in TIMES[1:] if t <= TIMES[-1] - LAG]     # a forecast and the full lag exist


def rmse(estimate, truth) -> float:
    return float(np.sqrt(np.mean((estimate - truth) ** 2)))


def setup(seed, *, tau_true=TAU, tau_model=TAU, q_std=Q_STD, n_members=N_MEMBERS, oversample=None):
    """Truth, observations, initial ensemble and forecast function. tau_true drives the truth's velocity
    error, tau_model the members' (the error model the forecast assumes); oversample: improved sampling of
    the initial ensemble; defaults: the canonical case."""
    truth_seq, ens_seq, model_seq, obs_seq, da_seq = np.random.SeedSequence(seed).spawn(5)
    model = Transport1D(N_CELLS)
    prior = GaussianSampler.from_grid(N_CELLS, std=LOG_STD, spacing=1.0 / N_CELLS, correlation_length=CORR_LENGTH,
                                      periodic=True)
    q_error = GaussianSampler.from_std([q_std])

    truth_rng = np.random.default_rng(truth_seq)                      # truth: a draw of the same prior
    c = np.exp(prior.sample(1, rng=truth_rng)[:, 0])
    q = q_error.sample(1, rng=truth_rng)[0, 0]
    truths, velocity = {TIMES[0]: c}, {TIMES[0]: q}
    for t0, t1 in pairwise(TIMES):
        q = ar1_step(q, q_error.sample(1, rng=truth_rng)[0, 0], dt=t1 - t0, tau=tau_true)
        truths[t1] = c = model.propagate(c, t1 - t0, U0 + q)
        velocity[t1] = q

    obs_rng = np.random.default_rng(obs_seq)
    idx = np.arange(OBS_EVERY // 2, N_CELLS, OBS_EVERY)
    R = observation_covariance(OBS_LOG_STD, n_obs=idx.size)
    observations = {t: Observations(np.log(truths[t][idx]) + OBS_LOG_STD * obs_rng.standard_normal(idx.size), idx, R)
                    for t in TIMES}                                   # log c observed, errors in log space

    ens_rng = np.random.default_rng(ens_seq)                          # members around log c = 0 (median 1)
    Z0 = np.vstack([generate_ensemble(np.zeros(N_CELLS), n_members, sampler=prior, rng=ens_rng,
                                      oversample=oversample),
                    q_error.sample(n_members, rng=ens_rng, oversample=oversample)])

    def new_forecast():                     # the same model-error draws in every run, so the runs are paired
        model_rng = np.random.default_rng(model_seq)

        def forecast(Z, t0, t1):                                      # z = [log c; q]; one call per interval
            q = ar1_step(Z[-1], q_error.sample(Z.shape[1], rng=model_rng)[0], dt=t1 - t0, tau=tau_model)
            return np.vstack([np.log(model.propagate(np.exp(Z[:-1]), t1 - t0, U0 + q)), q])
        return forecast

    return model, Z0, truths, velocity, observations, new_forecast, da_seq


def spread_ratio(states, truths) -> float:
    """Ensemble spread / RMSE of the mean in log space over the scored times (1: calibrated)."""
    Z = {t: states[t][:-1] for t in SCORED}
    spread = np.mean([np.sqrt(np.mean(Z[t].var(axis=1, ddof=1))) for t in SCORED])
    return float(spread / np.mean([rmse(Z[t].mean(axis=1), np.log(truths[t])) for t in SCORED]))


def run(seed=1, *, localization_radius=None, **setup_kwargs) -> dict:
    """One experiment; localization_radius localizes the field (only meaningful without a velocity error in
    the state, setup_kwargs q_std=0: a global q correlated with every cell would make it indefinite)."""
    model, Z0, truths, velocity, observations, new_forecast, da_seq = setup(seed, **setup_kwargs)
    localization = None if localization_radius is None else Localization(
        horizontal=np.append(model.x, 0.5)[:, None], horizontal_radius=localization_radius)
    free = run_sequential(new_forecast(), Z0, TIMES, {})
    out = run_sequential(new_forecast(), Z0, TIMES, observations, lag=LAG, localization=localization,
                         rng=np.random.default_rng(da_seq))
    estimates = {'free run': free.forecasts, 'forecast': out.forecasts, 'filtered': out.filtered,
                 'smoothed': out.smoothed}
    errors = {name: {float(t): rmse(np.exp(Z[:-1]).mean(axis=1), truths[t]) for t, Z in states.items()}
              for name, states in estimates.items()}
    errors['velocity'] = {name: {float(t): rmse(Z[-1].mean(), velocity[t]) for t, Z in estimates[name].items()}
                          for name in ('free run', 'filtered', 'smoothed')}
    t_plot, last = SCORED[-1], observations[SCORED[-1]]               # smoothing there uses later observations
    fields = {'time': t_plot, 'x': model.x.tolist(), 'truth': truths[t_plot].tolist(),
              'filtered_mean': np.exp(out.filtered[t_plot][:-1]).mean(axis=1).tolist(),
              'smoothed_mean': np.exp(out.smoothed[t_plot][:-1]).mean(axis=1).tolist(),
              'obs_x': model.x[last.indices].tolist(), 'obs': np.exp(last.values).tolist()}
    spread = {name: spread_ratio(states, truths) for name, states in estimates.items() if name != 'free run'}
    return {'seed': seed, 'errors': errors, 'spread_ratio': spread, 'fields': fields,
            'setup': {'n_cells': N_CELLS, 'n_members': N_MEMBERS, 'tau_true': TAU, 'tau_model': TAU, 'q_std': Q_STD,
                      'oversample': None, **setup_kwargs, 'localization_radius': localization_radius,
                      'log_std': LOG_STD, 'correlation_length': CORR_LENGTH, 'obs_log_std': OBS_LOG_STD, 'lag': LAG,
                      'times': TIMES.tolist(), 'scored_times': SCORED}}


def mean_over_scored(series) -> float:
    return float(np.mean([series[t] for t in SCORED]))


def ratios(res) -> dict:
    """Error ratios of one experiment (< 1: the first estimate is closer to the truth)."""
    e, v = res['errors'], res['errors']['velocity']
    m = {name: mean_over_scored(e[name]) for name in ('free run', 'forecast', 'filtered', 'smoothed')}
    mv = {name: mean_over_scored(v[name]) for name in v}
    return {
        'filter forecast / free run': m['forecast'] / m['free run'],
        'filter analysis / filter forecast': m['filtered'] / m['forecast'],
        'smoothed / filter analysis (retrospective)': m['smoothed'] / m['filtered'],
        'velocity error: filter / free run': mv['filtered'] / mv['free run'],
        'velocity error: smoothed / filter': mv['smoothed'] / mv['filtered'],
    }


def summarize(seeds) -> dict:
    per_seed = [ratios(run(s)) for s in seeds]
    return {key: {'median': float(np.median([r[key] for r in per_seed])),
                  'min': float(min(r[key] for r in per_seed)), 'max': float(max(r[key] for r in per_seed)),
                  'below_1': int(sum(r[key] < 1 for r in per_seed)), 'seeds': len(per_seed)}
            for key in per_seed[0]}


def _report(res):
    e, v = res['errors'], res['errors']['velocity']
    print('Concentration RMSE of the ensemble mean against the truth')
    print('  time   free run   forecast  filtered  smoothed   | velocity error: filtered  smoothed')
    for t in TIMES.tolist():
        print(f"  {t:4.2f}   {e['free run'][t]:.4f}     {e['forecast'][t]:.4f}    {e['filtered'][t]:.4f}    "
              f"{e['smoothed'][t]:.4f}     | {v['filtered'][t]:.4f}    {v['smoothed'][t]:.4f}")
    means = [mean_over_scored(e[name]) for name in ('free run', 'forecast', 'filtered', 'smoothed')]
    print(f'  mean over t = {SCORED[0]}-{SCORED[-1]}: free run {means[0]:.4f}  forecast {means[1]:.4f}  '
          f'filtered {means[2]:.4f}  smoothed {means[3]:.4f}')


def _report_summary(summary):
    n = next(iter(summary.values()))['seeds']
    print(f'\nSummary over {n} seeds (ratio < 1: first estimate better; t = {SCORED[0]}-{SCORED[-1]})')
    for key, v in summary.items():
        print(f"  {key:<44} median {v['median']:.3f}  range {v['min']:.3f}-{v['max']:.3f}  "
              f"below 1 in {v['below_1']}/{n}")


def _plot(res, path):
    import matplotlib.pyplot as plt
    f, e = res['fields'], res['errors']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    ax1.plot(f['x'], f['truth'], 'k', lw=1.5, label='truth')
    ax1.plot(f['x'], f['filtered_mean'], color='tab:blue', label='filtered mean')
    ax1.plot(f['x'], f['smoothed_mean'], color='tab:red', ls='--', label='smoothed mean')
    ax1.plot(f['obs_x'], f['obs'], 'o', ms=3, color='tab:green', label='observations')
    ax1.set(xlabel='x', ylabel='tracer', title=f"fields at t = {f['time']}")
    ax1.legend(fontsize=8)
    for name, style in (('free run', '-o'), ('forecast', '-o'), ('filtered', '--x'), ('smoothed', ':s')):
        label = 'smoothed (retrospective)' if name == 'smoothed' else name
        ax2.plot(list(e[name]), list(e[name].values()), style, label=label)
    ax2.set(xlabel='time', ylabel='RMSE of ensemble mean', yscale='log', title='sequential cycle')
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--seeds', type=int, default=0, help='also summarize seeds 1..N')
    p.add_argument('--json', help='write the numbers to this JSON file')
    p.add_argument('--plot', help='save a figure (needs matplotlib)')
    args = p.parse_args(argv)
    res = run(args.seed)
    _report(res)
    if args.seeds:
        res['summary'] = summarize(range(1, args.seeds + 1))
        _report_summary(res['summary'])
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2))
    if args.plot:
        _plot(res, args.plot)


if __name__ == '__main__':
    main()
