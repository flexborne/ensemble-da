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

Runs: free run (no observations), filter (lag 0) and fixed-lag smoother (lag LAG) via run_sequential.
Forecasts start from filtered states, so they are true forecasts; smoothed states are retrospective
estimates that also use observations up to LAG later. The earlier symmetric-window experiment of the
article is commit 123e762.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transport1d import Transport1D  # noqa: E402

from ensemble_da import (GaussianSampler, Observations, ar1_step, generate_ensemble,  # noqa: E402
                         observation_covariance, run_sequential)

N_CELLS, N_MEMBERS = 200, 100
LOG_STD, CORR_LENGTH = 0.5, 0.04                  # prior of log c: std and Gaussian correlation length
U0, Q_STD, TAU = 0.2, 0.03, 0.5                   # velocity, its AR(1) error: std and correlation time
OBS_EVERY, OBS_LOG_STD = 4, 0.10                  # observation network; log-space error (GSD = e^0.1)
LAG = 0.5
TIMES = np.linspace(0.0, 2.0, 9)                  # every 0.25
MODES = {'noda': None, 'filter': 0.0, 'smoother': LAG}


def rmse(estimate, truth) -> float:
    return float(np.sqrt(np.mean((estimate - truth) ** 2)))


def setup(seed):
    truth_seq, ens_seq, model_seq, obs_seq, da_seq = np.random.SeedSequence(seed).spawn(5)
    model = Transport1D(N_CELLS)
    prior = GaussianSampler.from_grid(N_CELLS, std=LOG_STD, spacing=1.0 / N_CELLS, correlation_length=CORR_LENGTH,
                                      periodic=True)
    q_error = GaussianSampler.from_std([Q_STD])

    truth_rng = np.random.default_rng(truth_seq)                      # truth: a draw of the same prior
    c = generate_ensemble(np.ones(N_CELLS), 1, sampler=prior, transform='log', rng=truth_rng)[:, 0]
    q = q_error.sample(1, rng=truth_rng)[0, 0]                         # q(0) ~ N(0, Q_STD^2), as for the members
    truths, velocity = {TIMES[0]: c}, {TIMES[0]: q}
    for t0, t1 in zip(TIMES, TIMES[1:]):
        q = ar1_step(q, q_error.sample(1, rng=truth_rng)[0, 0], dt=t1 - t0, tau=TAU)
        truths[t1] = c = model.propagate(c, t1 - t0, U0 + q)
        velocity[t1] = q

    obs_rng = np.random.default_rng(obs_seq)
    idx = np.arange(OBS_EVERY // 2, N_CELLS, OBS_EVERY)
    R = observation_covariance(OBS_LOG_STD, n_obs=idx.size)
    observations = {t: Observations(np.log(truths[t][idx]) + OBS_LOG_STD * obs_rng.standard_normal(idx.size), idx, R)
                    for t in TIMES}                                   # log c observed, errors in log space

    ens_rng = np.random.default_rng(ens_seq)
    Z0 = np.vstack([np.log(generate_ensemble(np.ones(N_CELLS), N_MEMBERS, sampler=prior, transform='log', rng=ens_rng)),
                    q_error.sample(N_MEMBERS, rng=ens_rng)])

    def new_forecast():                     # the same model-error draws in every run, so the runs are paired
        model_rng = np.random.default_rng(model_seq)

        def forecast(Z, t0, t1):                                      # z = [log c; q]; one call per interval
            q = ar1_step(Z[-1], q_error.sample(Z.shape[1], rng=model_rng)[0], dt=t1 - t0, tau=TAU)
            return np.vstack([np.log(model.propagate(np.exp(Z[:-1]), t1 - t0, U0 + q)), q])
        return forecast

    return model, Z0, truths, velocity, observations, new_forecast, da_seq


def run(seed=1) -> dict:
    model, Z0, truths, velocity, observations, new_forecast, da_seq = setup(seed)
    errors = {}
    for mode, lag in MODES.items():
        out = run_sequential(new_forecast(), Z0, TIMES, {} if lag is None else observations, lag=lag or 0.0,
                             rng=np.random.default_rng(da_seq))
        kinds = {'forecast': out.forecasts} if lag is None else {'forecast': out.forecasts, 'analysis': out.smoothed}
        errors[mode] = {kind: {float(t): rmse(np.exp(Z[:-1]).mean(axis=1), truths[t]) for t, Z in states.items()}
                        for kind, states in kinds.items()}
        errors[mode]['velocity'] = {float(t): rmse(Z[-1].mean(), velocity[t]) for t, Z in
                                    (out.forecasts if lag is None else out.smoothed).items()}
    final = out.smoothed[TIMES[-1]]
    last = observations[TIMES[-1]]
    fields = {'x': model.x.tolist(), 'truth': truths[TIMES[-1]].tolist(),
              'smoother_mean': np.exp(final[:-1]).mean(axis=1).tolist(),
              'obs_x': model.x[last.indices].tolist(), 'obs': np.exp(last.values).tolist()}
    return {'seed': seed, 'errors': errors, 'fields': fields,
            'setup': {'n_cells': N_CELLS, 'n_members': N_MEMBERS, 'log_std': LOG_STD, 'correlation_length': CORR_LENGTH,
                      'velocity_error_std': Q_STD, 'tau': TAU, 'obs_log_std': OBS_LOG_STD, 'lag': LAG,
                      'times': TIMES.tolist()}}


def mean_over_times(series) -> float:
    """Mean over t = 0.25 .. 1.75 (every estimate exists there; the smoother has full lag there)."""
    return float(np.mean([series[float(t)] for t in TIMES[1:-1]]))


def ratios(res) -> dict:
    """Error ratios of one experiment (< 1: the first estimate is closer to the truth)."""
    e = res['errors']
    m = {(mode, kind): mean_over_times(e[mode][kind]) for mode in e for kind in e[mode]}
    return {
        'filter forecast / free run': m['filter', 'forecast'] / m['noda', 'forecast'],
        'filter analysis / filter forecast': m['filter', 'analysis'] / m['filter', 'forecast'],
        'smoothed / filter analysis (retrospective)': m['smoother', 'analysis'] / m['filter', 'analysis'],
        'velocity error: filter / free run': m['filter', 'velocity'] / m['noda', 'velocity'],
        'velocity error: smoothed / filter': m['smoother', 'velocity'] / m['filter', 'velocity'],
    }


def summarize(seeds) -> dict:
    per_seed = [ratios(run(s)) for s in seeds]
    return {key: {'median': float(np.median([r[key] for r in per_seed])),
                  'min': float(min(r[key] for r in per_seed)), 'max': float(max(r[key] for r in per_seed)),
                  'below_1': int(sum(r[key] < 1 for r in per_seed)), 'seeds': len(per_seed)}
            for key in per_seed[0]}


def _report(res):
    e = res['errors']
    print('Concentration RMSE of the ensemble mean against the truth')
    print('  time   free run   filter forecast [analysis]   smoothed   | velocity error: filter  smoothed')
    for t in TIMES.tolist():
        print(f"  {t:4.2f}   {e['noda']['forecast'][t]:.4f}     {e['filter']['forecast'][t]:.4f}  "
              f"[{e['filter']['analysis'][t]:.4f}]          {e['smoother']['analysis'][t]:.4f}     | "
              f"{e['filter']['velocity'][t]:.4f}  {e['smoother']['velocity'][t]:.4f}")
    means = [mean_over_times(e[m][k]) for m, k in (('noda', 'forecast'), ('filter', 'forecast'), ('filter', 'analysis'),
                                                   ('smoother', 'analysis'))]
    print('  mean over t = 0.25-1.75: free run {:.4f}  filter forecast {:.4f} [analysis {:.4f}]  '
          'smoothed {:.4f}'.format(*means))


def _report_summary(summary):
    n = next(iter(summary.values()))['seeds']
    print(f'\nSummary over {n} seeds (ratio < 1: first estimate better)')
    for key, v in summary.items():
        print(f"  {key:<44} median {v['median']:.3f}  range {v['min']:.3f}-{v['max']:.3f}  "
              f"below 1 in {v['below_1']}/{n}")


def _plot(res, path):
    import matplotlib.pyplot as plt
    f, e = res['fields'], res['errors']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    ax1.plot(f['x'], f['truth'], 'k', lw=1.5, label='truth')
    ax1.plot(f['x'], f['smoother_mean'], color='tab:red', ls='--', label='smoothed mean')
    ax1.plot(f['obs_x'], f['obs'], 'o', ms=3, color='tab:green', label='observations')
    ax1.set(xlabel='x', ylabel='tracer', title=f'fields at t = {TIMES[-1]}')
    ax1.legend(fontsize=8)
    styles = {('noda', 'forecast'): '-o', ('filter', 'forecast'): '-o', ('filter', 'analysis'): '--x',
              ('smoother', 'analysis'): ':s'}
    for (mode, kind), style in styles.items():
        series = e[mode][kind]
        label = 'smoothed (retrospective)' if mode == 'smoother' else f'{mode} {kind}'
        ax2.plot(list(series), list(series.values()), style, label=label)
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
