'''
Sensitivity of the posterior to the KDE-based likelihood approximation (sample size, bandwidth).

For the target and scenario of an ibis_workflow.py run, K parameter sets are drawn once from a fixed
proposal q: a defensive mixture of the prior (weight --prior-weight) and a Gaussian fitted to the
run's final posterior sample with inflated covariance, or the prior alone (--proposal prior). For
every parameter set, 2 x sims forward simulations are run in two independent halves A and B, and
the KDE log density at every target piece is computed for the variants

    base        half A, Silverman bandwidth (the setting used in the paper)
    replicate   half B, Silverman bandwidth (independent repetition: Monte Carlo reference)
    double      A and B pooled, Silverman bandwidth (twice the likelihood sample size)
    bw<f>       half A, Silverman bandwidth times f (--bandwidths)

All variants share the parameter sets, and the bandwidth variants also share the simulations, so
differences between their posteriors are caused by the likelihood approximation alone. The
posterior of each variant is the self-normalised importance sample with weights
prior * L^(n_eff) / q, for several n_eff and revealed fractions.

Usage (from the repository root):
    python analysis/kde_sensitivity.py <ibis run folder> [--library 1000] [--proposal run|prior]
        [--bandwidths 0.5 0.75 1.5 2] [--neff 1 5 20] [--fractions 10 30 50 100] [--sims N]
        [--workers N] [--seed 1] [--out results]
    python analysis/kde_sensitivity.py --analyze <kde_sensitivity folder> [--neff ...] [--fractions ...]

Output folder results/<sc_name>_kdesens_<timestamp>/:
    run_info.json, library.npz (parameters, log q, log prior, per-variant log densities at the
    target pieces), summary.csv (weighted 5/50/95 % quantiles, ESS, k_hat, shift of the median and
    width of the 90 % interval relative to the base variant), kde_sensitivity.png
'''
import argparse
import json
import multiprocessing
import os
import sys
import time

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, os.getcwd())
from Basis.settings import Settings  # noqa: E402
from Basis.ibis import ess, pareto_khat  # noqa: E402
from Basis.ibis_debris import DebrisPrior, _init_worker, _parameters_for, _simulate, _W, LOG_ZERO_DENSITY  # noqa: E402
from Basis.fingerprintingKDE import createKDEFingerprint  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ibis_workflow import provenance  # noqa: E402


# ---------------------------------------------------------------------------------- proposal

class Proposal:
    '''defensive mixture of the prior and a Gaussian fitted to a posterior sample (course circular)'''

    def __init__(self, prior, sample=None, prior_weight=0.2, inflation=2.0):
        self.prior, self.names = prior, prior.names
        self.circ = [i for i, n in enumerate(self.names) if n == 'course']
        self.gauss = sample is not None
        self.prior_weight = prior_weight if self.gauss else 1.0
        if self.gauss:
            x = np.array(sample, dtype=float)
            self.mean = x.mean(axis=0)
            for i in self.circ:
                ang = np.deg2rad(x[:, i])
                self.mean[i] = np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360
            d = self._diff(x)
            self.cov = inflation * np.cov(d, rowvar=False)
            self.chol = np.linalg.cholesky(self.cov)
            self.logdet = 2 * np.sum(np.log(np.diag(self.chol)))

    def _diff(self, x):
        d = x - self.mean
        for i in self.circ:
            d[:, i] = (d[:, i] + 180) % 360 - 180
        return d

    def _log_gauss(self, theta):
        d0 = self._diff(theta)
        shifts = [0.0] if not self.circ else [-360.0, 0.0, 360.0]  # wrapped normal for the course
        terms = []
        for s in shifts:
            d = d0.copy()
            for i in self.circ:
                d[:, i] += s
            z = np.linalg.solve(self.chol, d.T)
            terms.append(-0.5 * np.sum(z ** 2, axis=0) - 0.5 * self.logdet - 0.5 * len(self.names) * np.log(2 * np.pi))
        return logsumexp(np.array(terms), axis=0)

    def sample(self, rng, n):
        if not self.gauss:
            return self.prior.sample(rng, n)
        from_prior = rng.random(n) < self.prior_weight
        theta = self.mean + rng.standard_normal((n, len(self.names))) @ self.chol.T
        for i in self.circ:
            theta[:, i] %= 360
        theta[from_prior] = self.prior.sample(rng, int(from_prior.sum()))
        return theta

    def logpdf(self, theta):
        with np.errstate(divide='ignore'):
            lp = self.prior.logpdf(theta)
            if not self.gauss:
                return lp
            return np.logaddexp(np.log(self.prior_weight) + lp, np.log(1 - self.prior_weight) + self._log_gauss(theta))


# ---------------------------------------------------------------------------------- worker side

def _logdens(pooled, factor):
    bw = 'silverman' if factor == 1 else (lambda kde, f=factor: kde.silverman_factor() * f)
    kde, _ = createKDEFingerprint(pooled, _W['parameters'].impactLoc, bw=bw)
    dens = kde(_W['target'])
    return np.where(dens > 0, np.log(np.where(dens > 0, dens, 1.0)), LOG_ZERO_DENSITY)


def _task(args):
    active, theta, seed, sims, factors = args
    rng = np.random.default_rng(seed)
    params = _parameters_for(active, theta)
    halves, failed = [], 0
    for _ in range(2):
        pooled = []
        for _ in range(sims):
            try:
                debris, _, _ = _simulate(rng, params)
            except Exception:
                failed += 1
                continue
            pooled.append(debris)
        halves.append(np.vstack(pooled))
    out = {'base': _logdens(halves[0], 1), 'replicate': _logdens(halves[1], 1),
           'double': _logdens(np.vstack(halves), 1)}
    for f in factors:
        out[f'bw{f:g}'] = _logdens(halves[0], f)
    return out, failed


# ---------------------------------------------------------------------------------- analysis

def weighted_quantiles(x, w, qs):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return np.interp(qs, cw / cw[-1], x[o])


def analyze(run_dir, neffs, fractions):
    lib = np.load(os.path.join(run_dir, 'library.npz'), allow_pickle=True)
    names, theta = list(lib['names']), lib['theta']
    variants = list(lib['variants'])
    base_lw0 = lib['logprior'] - lib['logq']
    n_target = lib['logdens_base'].shape[1]
    ok = np.isfinite(base_lw0)
    # course: express relative to the circular mean of the proposal sample for quantiles
    x = theta.copy()
    for i, n in enumerate(names):
        if n == 'course':
            ang = np.deg2rad(theta[ok, i])
            c = np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()))
            x[:, i] = c + ((theta[:, i] - c + 180) % 360 - 180)

    rows = []
    for frac in fractions:
        n = max(1, int(n_target * frac / 100))
        for neff in neffs:
            res = {}
            for v in variants:
                ld = lib[f'logdens_{v}']
                lw = np.full(len(theta), -np.inf)
                lw[ok] = base_lw0[ok] + neff * (ld[ok, :n].sum(axis=1) - np.log(n)) / n
                w = np.exp(lw - lw[ok].max())
                q = np.array([weighted_quantiles(x[ok, i], w[ok], [0.05, 0.5, 0.95]) for i in range(len(names))])
                res[v] = (q, ess(lw[ok]), pareto_khat(lw[ok]))
            qb = res['base'][0]
            for v in variants:
                q, e, k = res[v]
                for i, name in enumerate(names):
                    width_b = qb[i, 2] - qb[i, 0]
                    rows.append(dict(fraction=frac, n_eff=neff, variant=v, parameter=name, q05=q[i, 0], q50=q[i, 1],
                                     q95=q[i, 2], ess=e, khat=k, median_shift=(q[i, 1] - qb[i, 1]) / width_b,
                                     width_ratio=(q[i, 2] - q[i, 0]) / width_b))
    keys = list(rows[0].keys())
    with open(os.path.join(run_dir, 'summary.csv'), 'w') as f:
        f.write(','.join(keys) + '\n')
        for r in rows:
            f.write(','.join(f'{r[k]:.4g}' if isinstance(r[k], float) else str(r[k]) for k in keys) + '\n')

    print('median shift and 90 % width relative to the base variant (shift in units of the base 90 % width)')
    for frac in fractions:
        for neff in neffs:
            sel = [r for r in rows if r['fraction'] == frac and r['n_eff'] == neff]
            print(f'\n{frac:g} % revealed, n_eff {neff:g}  (ESS / k_hat: '
                  + ', '.join(f'{v} {next(r for r in sel if r["variant"] == v)["ess"]:.0f}/'
                              f'{next(r for r in sel if r["variant"] == v)["khat"]:.2f}' for v in variants) + ')')
            for name in names:
                cells = [f'{v} {r["median_shift"]:+.2f}/{r["width_ratio"]:.2f}'
                         for v in variants if v != 'base' for r in sel if r['variant'] == v and r['parameter'] == name]
                qb = next(r for r in sel if r['variant'] == 'base' and r['parameter'] == name)
                print(f'  {name:9s} base {qb["q05"]:8.2f} {qb["q50"]:8.2f} {qb["q95"]:8.2f} | ' + ' | '.join(cells))

    # agreement of the likelihood approximations: rank correlation of the mean log density (100 %)
    from scipy.stats import spearmanr
    mean_ld = {v: lib[f'logdens_{v}'][ok].mean(axis=1) for v in variants}
    print('\nrank correlation of the mean log density with the base variant (all pieces): '
          + ', '.join(f'{v} {spearmanr(mean_ld["base"], mean_ld[v]).statistic:.3f}' for v in variants if v != 'base'))
    plot(run_dir, lib, x, ok, names, variants, base_lw0, n_target, neffs, fractions)


def plot(run_dir, lib, x, ok, names, variants, base_lw0, n_target, neffs, fractions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = n_target
    neff_rows = [v for v in neffs if v in (1, 5)] or neffs[:1]
    fig, axes = plt.subplots(len(neff_rows), len(names), figsize=(3.2 * len(names), 2.8 * len(neff_rows)),
                             squeeze=False)
    colors = {'base': 'k', 'replicate': '0.55', 'double': 'C3'}
    for r, neff in enumerate(neff_rows):
        for v in variants:
            lw = np.full(len(x), -np.inf)
            lw[ok] = base_lw0[ok] + neff * (lib[f'logdens_{v}'][ok, :n].sum(axis=1) - np.log(n)) / n
            w = np.exp(lw - lw[ok].max())
            for i, name in enumerate(names):
                ax = axes[r, i]
                lo, hi = np.percentile(x[ok, i], [0.5, 99.5])
                ax.hist(x[ok, i], bins=np.linspace(lo, hi, 31), weights=w[ok], density=True, histtype='step',
                        color=colors.get(v), lw=1.6 if v in colors else 1.0, label=v)
                ax.set_title(f'{name}, n_eff {neff:g}', fontsize=9)
    axes[0, -1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, 'kde_sensitivity.png'), dpi=130)


# ---------------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', nargs='?', help='ibis_workflow.py run folder (target, config, posterior sample)')
    parser.add_argument('--analyze', help='only recompute summary.csv and the figure of an existing folder')
    parser.add_argument('--library', type=int, default=1000)
    parser.add_argument('--proposal', choices=['run', 'prior'], default='run')
    parser.add_argument('--prior-weight', type=float, default=0.2)
    parser.add_argument('--inflation', type=float, default=2.0, help='factor on the fitted posterior covariance')
    parser.add_argument('--bandwidths', type=float, nargs='+', default=[0.5, 0.75, 1.5, 2.0])
    parser.add_argument('--neff', type=float, nargs='+', default=[1, 5, 20])
    parser.add_argument('--fractions', type=float, nargs='+', default=[10, 30, 50, 100])
    parser.add_argument('--sims', type=int, help='simulations per KDE half (default: as in the run)')
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--out', default='results')
    args = parser.parse_args()
    if args.analyze:
        analyze(args.analyze, args.neff, args.fractions)
        return
    if not args.run:
        parser.error('give an ibis run folder or --analyze')

    info_run = json.load(open(os.path.join(args.run, 'run_info.json')))
    settings = Settings()
    settings.get_from_txt(info_run['config'])
    for kv in info_run['arguments'].get('set') or []:
        k, v = kv.split('=', 1)
        settings.set(k, Settings.parse_value(v))
    sims = args.sims or info_run['sims_per_kde']
    target = np.load(os.path.join(args.run, 'target.npy'))
    prior = DebrisPrior(settings)
    post = np.load(os.path.join(args.run, 'snapshot_100.npz'), allow_pickle=True)['sample'] \
        if args.proposal == 'run' else None
    proposal = Proposal(prior, post, args.prior_weight, args.inflation)

    rng = np.random.default_rng(args.seed)
    theta = proposal.sample(rng, args.library)
    logq = proposal.logpdf(theta)
    with np.errstate(divide='ignore'):
        logprior = prior.logpdf(theta)
    inside = np.isfinite(logprior)
    seeds = rng.integers(0, 2 ** 63 - 1, size=args.library)

    run_dir = os.path.join(args.out, f'{settings.get("sc_name")}_kdesens_{time.strftime("%Y%m%d_%H%M%S")}')
    os.makedirs(run_dir)
    info = {'ibis_run': args.run, 'config': info_run['config'], 'arguments': vars(args), 'inferred': prior.names,
            'sims_per_half': sims, 'n_target': len(target), 'library_in_support': int(inside.sum()),
            'start': time.strftime('%Y-%m-%d %H:%M:%S'), **provenance()}
    with open(os.path.join(run_dir, 'run_info.json'), 'w') as f:
        json.dump(info, f, indent=2, default=str)
    print(f'run folder {run_dir}\n{len(target)} target pieces; {args.library} parameter sets '
          f'({inside.sum()} in the prior support) x 2 x {sims} simulations; proposal {args.proposal}; '
          f'{args.workers} workers', flush=True)

    variants = ['base', 'replicate', 'double'] + [f'bw{f:g}' for f in args.bandwidths]
    logdens = {v: np.full((args.library, len(target)), np.nan) for v in variants}
    idx = np.flatnonzero(inside)
    tasks = [(prior.active, theta[i], seeds[i], sims, args.bandwidths) for i in idx]
    ctx = multiprocessing.get_context('spawn')
    t0, failed = time.perf_counter(), 0
    with ctx.Pool(args.workers, initializer=_init_worker, initargs=(settings, target, True)) as pool:
        for k, (i, (out, fl)) in enumerate(zip(idx, pool.imap(_task, tasks, chunksize=1))):
            failed += fl
            for v in variants:
                logdens[v][i] = out[v]
            if (k + 1) % 50 == 0 or k + 1 == len(idx):
                print(f'{k + 1}/{len(idx)} parameter sets, {time.perf_counter() - t0:.0f} s', flush=True)

    np.savez_compressed(os.path.join(run_dir, 'library.npz'), theta=theta, logq=logq, logprior=logprior,
                        seeds=seeds, names=prior.names, variants=variants, target=target,
                        **{f'logdens_{v}': logdens[v] for v in variants})
    info.update(end=time.strftime('%Y-%m-%d %H:%M:%S'), hours=(time.perf_counter() - t0) / 3600,
                simulations_failed=failed)
    with open(os.path.join(run_dir, 'run_info.json'), 'w') as f:
        json.dump(info, f, indent=2, default=str)
    analyze(run_dir, args.neff, args.fractions)
    print(f'\nwrote {run_dir}', flush=True)


if __name__ == '__main__':
    main()
