"""Paired scenario comparisons on the twin experiment (examples/demo_transport_1d.py).

Every scenario uses the same seeds; within a comparison the truth, observations and random streams are
identical, only the error model of the forecast (or the localization) differs. For each comparison the
geometric mean over seeds of the ratio of scored RMSEs is reported with a 95% interval (t on log ratios)
and the number of seeds below 1; a better model need not win every seed. Spread / RMSE (log space)
reports the calibration of each scenario's ensembles.

  error model  : the truth's velocity error is AR(1) with tau = 0.5; the forecast assumes tau = 0.5
                 (correct), 0 (white), 0.15, 5 or inf (constant).
  parameter    : a constant velocity error (tau = inf) estimated as a constant, or modelled as AR(1).
  localization : 20 members, no velocity error (field only), localized (radius 0.08) or not.

    python benchmarks/scenarios.py [--seeds 40] [--plot] [--out PATH]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'examples'))
from environment import environment, write_json  # noqa: E402

import demo_transport_1d as demo  # noqa: E402

SCENARIOS = {
    'AR(1) error, tau correct (0.5)': {},
    'AR(1) error, model white (tau 0)': {'tau_model': 0.0},
    'AR(1) error, model tau 0.15': {'tau_model': 0.15},
    'AR(1) error, model tau 5': {'tau_model': 5.0},
    'AR(1) error, model constant': {'tau_model': np.inf},
    'constant error, estimated as constant': {'tau_true': np.inf, 'tau_model': np.inf},
    'constant error, modelled as AR(1) 0.5': {'tau_true': np.inf, 'tau_model': 0.5},
    'field only, 20 members, unlocalized': {'q_std': 0.0, 'n_members': 20},
    'field only, 20 members, localized 0.08': {'q_std': 0.0, 'n_members': 20, 'localization_radius': 0.08},
    'AR(1) error, tau correct, oversample 4': {'oversample': 4},                  # improved sampling (Evensen)
    'field only, 20 unlocalized, oversample 4': {'q_std': 0.0, 'n_members': 20, 'oversample': 4},
    'field only, 20 localized, oversample 4': {'q_std': 0.0, 'n_members': 20, 'localization_radius': 0.08,
                                               'oversample': 4},
}
COMPARISONS = [  # (scenario, reference)
    ('AR(1) error, model white (tau 0)', 'AR(1) error, tau correct (0.5)'),
    ('AR(1) error, model tau 0.15', 'AR(1) error, tau correct (0.5)'),
    ('AR(1) error, model tau 5', 'AR(1) error, tau correct (0.5)'),
    ('AR(1) error, model constant', 'AR(1) error, tau correct (0.5)'),
    ('constant error, estimated as constant', 'constant error, modelled as AR(1) 0.5'),
    ('field only, 20 members, localized 0.08', 'field only, 20 members, unlocalized'),
    ('AR(1) error, tau correct, oversample 4', 'AR(1) error, tau correct (0.5)'),
    ('field only, 20 unlocalized, oversample 4', 'field only, 20 members, unlocalized'),
    ('field only, 20 localized, oversample 4', 'field only, 20 members, localized 0.08'),
]
METRICS = ('forecast', 'filtered', 'smoothed', 'velocity')


def scored(res):
    e = res['errors']
    out = {k: demo.mean_over_scored(e[k]) for k in ('free run', 'forecast', 'filtered', 'smoothed')}
    out['velocity'] = demo.mean_over_scored(e['velocity']['filtered'])
    return out


def interval(ratios):
    logs = np.log(ratios)
    half = stats.t.ppf(0.975, logs.size - 1) * logs.std(ddof=1) / np.sqrt(logs.size)
    return float(np.exp(logs.mean())), float(np.exp(logs.mean() - half)), float(np.exp(logs.mean() + half))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--seeds', type=int, default=40)
    p.add_argument('--plot', action='store_true', help='also write <out>.png (needs matplotlib)')
    p.add_argument('--out', default=str(Path(__file__).resolve().parent / 'results' / 'scenarios'))
    args = p.parse_args(argv)
    seeds = range(1, args.seeds + 1)
    per = {name: [] for name in SCENARIOS}
    for name, kw in SCENARIOS.items():
        for s in seeds:
            res = demo.run(s, **kw)
            per[name].append({**scored(res), 'spread_filtered': res['spread_ratio']['filtered'],
                              'spread_smoothed': res['spread_ratio']['smoothed']})
    summary = {}
    for name, rows in per.items():
        summary[name] = {
            'filter forecast / free run': interval(np.array([r['forecast'] / r['free run'] for r in rows])),
            'smoothed / filtered': interval(np.array([r['smoothed'] / r['filtered'] for r in rows])),
            'spread / RMSE filtered (median)': float(np.median([r['spread_filtered'] for r in rows])),
            'spread / RMSE smoothed (median)': float(np.median([r['spread_smoothed'] for r in rows]))}
    comparisons = []
    for a, b in COMPARISONS:
        for m in METRICS:
            if m == 'velocity' and 'field only' in a:
                continue
            ratios = np.array([ra[m] / rb[m] for ra, rb in zip(per[a], per[b], strict=True)])
            gm, lo, hi = interval(ratios)
            comparisons.append({'scenario': a, 'reference': b, 'metric': m, 'geometric_mean_ratio': gm,
                                'ci95': [lo, hi], 'below_1': int((ratios < 1).sum()), 'seeds': ratios.size})
    print(f'{len(seeds)} paired seeds, scored times {demo.SCORED[0]}-{demo.SCORED[-1]}\n')
    print(f"{'scenario':<42}{'forecast/free':>15}{'smoothed/filtered':>20}{'spread/RMSE filt':>18}{'smoothed':>10}")
    for name, v in summary.items():
        print(f"{name:<42}{v['filter forecast / free run'][0]:>15.3f}{v['smoothed / filtered'][0]:>20.3f}"
              f"{v['spread / RMSE filtered (median)']:>18.2f}{v['spread / RMSE smoothed (median)']:>10.2f}")
    print('\npaired ratios (scenario / reference), geometric mean [95% CI], seeds below 1')
    for c in comparisons:
        print(f"  {c['scenario']:<40} / {c['reference']:<38} {c['metric']:<9} {c['geometric_mean_ratio']:.3f} "
              f"[{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}]  {c['below_1']}/{c['seeds']}")
    out = Path(args.out)
    settings = {k: {kk: vv if np.isfinite(vv) else str(vv) for kk, vv in v.items()} for k, v in SCENARIOS.items()}
    write_json(out.with_suffix('.json'), {'environment': environment(), 'seeds': args.seeds,
                                          'scored_times': demo.SCORED, 'scenarios': settings,
                                          'summary': summary, 'comparisons': comparisons})
    with open(out.with_suffix('.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['scenario', 'reference', 'metric', 'geometric_mean_ratio', 'ci95_low', 'ci95_high', 'below_1',
                    'seeds'])
        for c in comparisons:
            w.writerow([c['scenario'], c['reference'], c['metric'], c['geometric_mean_ratio'], *c['ci95'],
                        c['below_1'], c['seeds']])
    if args.plot:
        import matplotlib.pyplot as plt
        rows = [c for c in comparisons if c['metric'] in ('filtered', 'velocity')]
        fig, ax = plt.subplots(figsize=(9, 0.38 * len(rows) + 1.2))
        y = np.arange(len(rows))
        gm = np.array([c['geometric_mean_ratio'] for c in rows])
        ci = np.array([c['ci95'] for c in rows])
        ax.errorbar(gm, y, xerr=[gm - ci[:, 0], ci[:, 1] - gm], fmt='o', capsize=3)
        ax.axvline(1.0, color='k', lw=0.8)
        ax.set_yticks(y, [f"{c['scenario']} ({c['metric']})" for c in rows], fontsize=7)
        ax.set(xscale='log', xlabel='scenario / reference, geometric mean with 95% CI (< 1: scenario better)')
        fig.tight_layout()
        fig.savefig(out.with_suffix('.png'), dpi=150, bbox_inches='tight')
    print(f'\nwritten {out.with_suffix(".json")}, {out.with_suffix(".csv")}' + (', .png' if args.plot else ''))


if __name__ == '__main__':
    main()
