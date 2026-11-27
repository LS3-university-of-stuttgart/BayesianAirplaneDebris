'''
Summarise an ibis_workflow.py run: final posterior from the archive (and the particles),
compared with the prior, the true crash parameters (synthetic scenarios) and the posterior of
the original submission (last iteration of <export>/<sc_name>/<sc_name>_samples.txt).

Usage (from the repository root):
    python analysis/analyze_ibis_run.py results/<run folder> [--old export/<sc_name>/<sc_name>_samples.txt]
'''
import argparse
import ast
import json
import os
import pickle
import re
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.getcwd())
from Basis.settings import Settings  # noqa: E402
from Basis.ibis import IBIS, ess, pareto_khat  # noqa: E402
from Basis.ibis_debris import DebrisPrior, PARAM_NAMES  # noqa: E402

TRUTH_KEYS = {'course': 'course', 'planeVel': 'planeVel', 'sinkRate': 'sinkRate', 'phi': 'phi', 'c': 'c', 'b': 'b'}


def weighted_quantiles(x, w, qs=(0.05, 0.5, 0.95)):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return np.interp(qs, cw / cw[-1], x[o])


def old_posterior(path, names):
    '''parameter samples of the last iteration in the original workflow's samples.txt'''
    blocks, cur = [], None
    for line in open(path):
        if line.startswith('Iteration'):
            cur = []
            blocks.append(cur)
        elif cur is not None and '(' in line:
            cur.append(ast.literal_eval(re.search(r'\(.*\)', line).group(0)))
    rows = np.array([[np.nan if v is None else v for v in r] for r in blocks[-1]], dtype=float)
    return rows[:, [PARAM_NAMES.index(n) for n in names]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--old', help='samples.txt of the original run (default: derived from sc_name)')
    args = parser.parse_args()

    info = json.load(open(os.path.join(args.run, 'run_info.json')))
    state = pickle.load(open(os.path.join(args.run, 'state.pkl'), 'rb'))
    settings = Settings()
    settings.get_from_txt(info['config'])
    for kv in info['arguments'].get('set') or []:
        k, v = kv.split('=', 1)
        settings.set(k, Settings.parse_value(v))
    prior = DebrisPrior(settings)
    names = state['names']
    n_target = info['n_target']
    n_eff = info['arguments']['n_eff']

    # archive estimate for the full data
    ibis = IBIS(prior.space, None, prior.logpdf, prior.sample)
    ibis.records = state['records']
    theta = state['archive_theta']
    loglik = n_eff * (state['archive_logdens'][:, :n_target].sum(axis=1) - np.log(n_target)) / n_target
    logw = prior.logpdf(theta) + loglik - ibis.log_qmix(theta)
    w = np.exp(logw - logw.max())
    wp = np.exp(state['logw'] - state['logw'].max())

    sc = settings.get('sc_name')
    old_path = args.old or os.path.join('export', sc, f'{sc}_samples.txt')
    old = old_posterior(old_path, names) if os.path.exists(old_path) else None
    truth = None
    if not settings.get('import_target') if 'import_target' in settings.settings else True:
        truth = np.array([settings.get(TRUTH_KEYS[n]) for n in names], dtype=float)
    prior_draws = prior.sample(np.random.default_rng(0), 20000)

    print(f'{args.run}\ncommit {info["git_commit"][:7]} (dirty: {info["git_dirty"]}), {info["hours"]:.2f} h, '
          f'{info["kdes_built"]} KDEs, lost pieces {info["pieces_lost"]} of {info["pieces_created"]}')
    print(f'archive: {len(theta)} entries, ESS {ess(logw):.0f}, k_hat {pareto_khat(logw):.2f}; '
          f'particles: ESS {ess(state["logw"]):.0f}, {len(np.unique(state["theta"], axis=0))} unique\n')
    header = f'{"parameter":10s} {"truth":>8s} {"prior 5/50/95":>24s} {"archive 5/50/95":>24s} {"particles 5/50/95":>24s}'
    print(header + (f' {"original 5/50/95":>24s}' if old is not None else '') + '  truth in 90 %: archive / original')
    fmt = lambda q: '/'.join(f'{v:.3g}' for v in q)
    for i, n in enumerate(names):
        qa, qp = weighted_quantiles(theta[:, i], w), weighted_quantiles(state['theta'][:, i], wp)
        line = f'{n:10s} {truth[i] if truth is not None else np.nan:8.3g} {fmt(np.quantile(prior_draws[:, i], [.05, .5, .95])):>24s} ' \
               f'{fmt(qa):>24s} {fmt(qp):>24s}'
        if old is not None:
            qo = np.quantile(old[:, i], [.05, .5, .95])
            line += f' {fmt(qo):>24s}'
        if truth is not None:
            line += f'  {"yes" if qa[0] <= truth[i] <= qa[2] else "NO":>5s}'
            if old is not None:
                line += f' / {"yes" if qo[0] <= truth[i] <= qo[2] else "NO"}'
        print(line)

    fig, axs = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.2))
    for i, (ax, n) in enumerate(zip(np.atleast_1d(axs), names)):
        lo, hi = np.quantile(prior_draws[:, i], [0.002, 0.998])
        bins = np.linspace(lo, hi, 35)
        ax.hist(prior_draws[:, i], bins=bins, density=True, color='0.85', label='prior')
        ax.hist(theta[:, i], bins=bins, weights=w, density=True, histtype='step', lw=1.8, color='tab:orange',
                label='revised (archive)')
        if old is not None:
            ax.hist(old[:, i], bins=bins, density=True, histtype='step', lw=1.4, color='k', ls='--', label='original')
        if truth is not None:
            ax.axvline(truth[i], color='r', lw=1.2, label='truth')
        ax.set_xlabel(n)
        ax.set_yticks([])
    np.atleast_1d(axs)[-1].legend(fontsize=7)
    fig.suptitle(f'{sc}: posterior after all debris (revised IBIS vs original submission)')
    fig.tight_layout()
    out = os.path.join(args.run, 'posterior_comparison.png')
    fig.savefig(out, dpi=140)
    print(f'\nwrote {out}')


if __name__ == '__main__':
    main()
