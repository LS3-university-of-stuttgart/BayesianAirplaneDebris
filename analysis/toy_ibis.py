'''
Toy tests of the IBIS + archive implementation and of the KDE likelihood approximation
against exact posteriors.

Two toy debris fields with analytic per-piece densities, parameters theta = (course, length, width):
  gaussian: pieces (x, y) = R(course) (length * u, width * v), u ~ N(1, 1), v ~ N(0, 1).
            Gaussian pieces are the best case for Silverman's rule.
  mixture:  pieces (mass, x, y): 40 % in a cluster near the impact, 60 % in an elongated tail
            downrange; log-normal mass whose mean grows with downrange distance. Raw mass enters
            the KDE as first column, as in the debris workflow.
Uniform priors; target p(theta) * exp(n_eff * mean_j log f_theta(y_j)), computed exactly on a grid.
Pieces are revealed close-biased (nearest first) in 19 steps from 10 % to 100 %.

Experiments, each for n_eff = 1 (setting of the paper) and n_eff = 10 (stress test that
amplifies likelihood errors):
  correctness: IBIS with the exact density (algorithm only) and with a KDE (10 fields, Silverman)
  sensitivity: KDE from 2, 5, 10, 40 simulated fields (Silverman), and bandwidth 0.5, 0.75, 1.5,
               2 x Silverman at 10 fields. (Scott's rule equals Silverman's in 2-D and differs by
               about 3 % in 3-D, so it is not varied separately.)

Usage (from the repository root):
    python analysis/toy_ibis.py [--experiment all|correctness|sensitivity] [--workers 14]
        [--seeds-exact 5] [--seeds-kde 3] [--particles 200] [--out analysis/output/toy]
'''
import argparse
import multiprocessing
import os
import sys
import time

import numpy as np
from scipy.stats import gaussian_kde, wasserstein_distance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.getcwd())
from Basis.ibis import IBIS, ParameterSpace, ess  # noqa: E402

SPACE = ParameterSpace(['course', 'length', 'width'], [0, 5, 2], [360, 60, 30], circular=['course'])
TRUTH = np.array([130.0, 25.0, 8.0])
N_PIECES = 120
PERCENTAGES = np.arange(10, 101, 5)
LOG_VOLUME = np.log(360 * 55 * 28)
GRID_AXES = [np.arange(0, 360, 1.0), np.arange(5, 60.01, 0.5), np.arange(2, 30.01, 0.25)]
LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)


def prior_logpdf(theta):
    return np.where(SPACE.in_support(theta), -LOG_VOLUME, -np.inf)


def prior_sample(rng, n):
    return rng.uniform(SPACE.lower, SPACE.upper, size=(n, SPACE.d))


def norm_logpdf(x, mu, sd):
    return -0.5 * ((x - mu) / sd) ** 2 - np.log(sd) - LOG_SQRT_2PI


def local_coordinates(theta, x, y):
    '''downrange (u) and crossrange (v) coordinates of pieces for each parameter set: (G, n)'''
    a = np.deg2rad(theta[:, 0])[:, None]
    c, s = np.cos(a), np.sin(a)
    return x[None, :] * c + y[None, :] * s, -x[None, :] * s + y[None, :] * c


def to_global(theta, u, v):
    a = np.deg2rad(theta[0])
    return np.cos(a) * u - np.sin(a) * v, np.sin(a) * u + np.cos(a) * v


class GaussianToy:
    name = 'gaussian'

    def simulate(self, theta, n, rng):
        x, y = to_global(theta, theta[1] * rng.normal(1, 1, n), theta[2] * rng.normal(0, 1, n))
        return np.column_stack([x, y])

    def logpdf(self, theta, data):
        u, v = local_coordinates(theta, data[:, 0], data[:, 1])
        length, width = theta[:, 1, None], theta[:, 2, None]
        return norm_logpdf(u, length, length) + norm_logpdf(v, 0, width)


class MixtureToy:
    name = 'mixture'
    P_CLUSTER, MU0, BETA, SIGMA_M = 0.4, 2.0, 1.5, 1.0

    def simulate(self, theta, n, rng):
        length, width = theta[1], theta[2]
        cluster = rng.uniform(size=n) < self.P_CLUSTER
        u = np.where(cluster, rng.normal(0.1 * length, 0.1 * length, n), rng.normal(length, 0.4 * length, n))
        v = np.where(cluster, rng.normal(0, 0.3 * width, n), rng.normal(0, width, n))
        mass = np.exp(self.MU0 + self.BETA * u / length + self.SIGMA_M * rng.standard_normal(n))
        x, y = to_global(theta, u, v)
        return np.column_stack([mass, x, y])

    def logpdf(self, theta, data):
        u, v = local_coordinates(theta, data[:, 1], data[:, 2])
        length, width = theta[:, 1, None], theta[:, 2, None]
        cluster = np.log(self.P_CLUSTER) + norm_logpdf(u, 0.1 * length, 0.1 * length) + norm_logpdf(v, 0, 0.3 * width)
        tail = np.log(1 - self.P_CLUSTER) + norm_logpdf(u, length, 0.4 * length) + norm_logpdf(v, 0, width)
        logm = np.log(data[:, 0])[None, :]
        return np.logaddexp(cluster, tail) - logm + norm_logpdf(logm, self.MU0 + self.BETA * u / length, self.SIGMA_M)


TOYS = {'gaussian': GaussianToy(), 'mixture': MixtureToy()}


def target_pieces(toy):
    '''the observed debris field, ordered nearest first (same for every run)'''
    pieces = toy.simulate(TRUTH, N_PIECES, np.random.default_rng(2026))
    return pieces[np.argsort(np.hypot(pieces[:, -2], pieces[:, -1]))]


class ToyModel:
    '''
    Likelihood objects store the log density at all target pieces; a data step with n revealed
    pieces averages the first n (pieces are revealed in a fixed order).
    '''

    def __init__(self, toy, pieces, mode, n_eff, sims=10, bw=1.0):
        self.toy, self.pieces, self.mode, self.n_eff, self.sims, self.bw = toy, pieces, mode, n_eff, sims, bw

    def build(self, thetas, rng):
        if self.mode == 'exact':
            return list(self.toy.logpdf(thetas, self.pieces))
        rows = []
        for t in thetas:
            kde = gaussian_kde(self.toy.simulate(t, self.sims * N_PIECES, rng).T,
                               bw_method=lambda k: k.silverman_factor() * self.bw)
            dens = kde(self.pieces.T)
            # zero density gets the same floor as in fingerprintingKDE.evaluateKDEFingerprint
            rows.append(np.where(dens > 0, np.log(np.where(dens > 0, dens, 1.0)), -1000.0))
        return rows

    def loglik(self, liks, data):
        return self.n_eff * np.mean(np.array(liks)[:, :len(data)], axis=1)


def grid_mean_logpdf(toy, data, chunk=20000):
    mesh = np.stack(np.meshgrid(*GRID_AXES, indexing='ij'), axis=-1).reshape(-1, 3)
    out = np.empty(len(mesh))
    for s in range(0, len(mesh), chunk):
        out[s:s + chunk] = np.mean(toy.logpdf(mesh[s:s + chunk], data), axis=1)
    return mesh, out


def grid_posterior(mean_logpdf, n_eff):
    logp = n_eff * mean_logpdf
    p = np.exp(logp - logp.max())
    p /= p.sum()
    pg = p.reshape([len(a) for a in GRID_AXES])
    marginals = [pg.sum(axis=tuple(j for j in range(3) if j != i)) for i in range(3)]
    return p, marginals


def weighted_quantiles(x, w, qs=(0.05, 0.5, 0.95)):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return np.interp(qs, cw / cw[-1], x[o])


def compare(marginals, theta, w):
    '''per parameter: Wasserstein-1 distance and mean bias in exact posterior SDs, and SD ratio'''
    w = w / w.sum()
    out = {'w1': [], 'bias': [], 'sd_ratio': []}
    for i, (x, p) in enumerate(zip(GRID_AXES, marginals)):
        mean, sd = np.sum(p * x), np.sqrt(np.sum(p * (x - np.sum(p * x)) ** 2))
        m_s = np.sum(w * theta[:, i])
        out['w1'].append(wasserstein_distance(theta[:, i], x, w, p) / sd)
        out['bias'].append((m_s - mean) / sd)
        out['sd_ratio'].append(np.sqrt(np.sum(w * (theta[:, i] - m_s) ** 2)) / sd)
    return {k: np.array(v) for k, v in out.items()}


def run_config(cfg):
    toy = TOYS[cfg['toy']]
    pieces = target_pieces(toy)
    steps = [pieces[:int(N_PIECES * p / 100)] for p in PERCENTAGES]
    model = ToyModel(toy, pieces, cfg['mode'], cfg['n_eff'], cfg['sims'], cfg['bw'])
    t0 = time.perf_counter()
    ibis = IBIS(SPACE, model, prior_logpdf, prior_sample, n_particles=cfg['particles'],
                rng=np.random.default_rng(100 + cfg['seed']))
    ibis.initialize()
    for data in steps:
        ibis.step(data)
    theta_a, logw_a = ibis.archive_estimate(steps[-1])
    _, diag = ibis.posterior_sample(steps[-1], cfg['particles'], rng=np.random.default_rng(cfg['seed']))
    result = dict(cfg, seconds=time.perf_counter() - t0, moves=sum(h['moves'] for h in ibis.history),
                  resamplings=sum(h['resampled'] for h in ibis.history), chosen=diag['estimator'],
                  archive_size=diag['archive_size'], archive_ess=diag['archive_ess'], khat=diag['archive_khat'],
                  particle_ess=ess(ibis.logw))
    for est, th, lw in (('archive', theta_a, logw_a), ('particles', ibis.theta, ibis.logw)):
        w = np.exp(lw - lw.max())
        result[est] = compare(cfg['marginals'], th, w)
        if cfg['seed'] == 0:
            result[est + '_sample'] = (th, w)
    return result


def label(r):
    if r['mode'] == 'exact':
        return 'exact density'
    return f'KDE {r["sims"]} fields, {r["bw"]:g}x Silverman'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--experiment', default='all', choices=['all', 'correctness', 'sensitivity'])
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument('--seeds-exact', type=int, default=5)
    parser.add_argument('--seeds-kde', type=int, default=3)
    parser.add_argument('--particles', type=int, default=200)
    parser.add_argument('--out', default='analysis/output/toy')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # exact posteriors and iid reference error per toy and n_eff
    grids, reference = {}, {}
    rng = np.random.default_rng(1)
    for name, toy in TOYS.items():
        t0 = time.perf_counter()
        mesh, mean_logpdf = grid_mean_logpdf(toy, target_pieces(toy))
        for n_eff in (1, 10):
            p, marginals = grid_posterior(mean_logpdf, n_eff)
            grids[(name, n_eff)] = marginals
            ref = [compare(marginals, mesh[rng.choice(len(mesh), args.particles, p=p)], np.ones(args.particles))['w1']
                   for _ in range(20)]
            reference[(name, n_eff)] = np.mean(ref, axis=0)
            print(f'{name:8s} n_eff {n_eff:2d}: exact posterior 5/50/95% ' + ', '.join(
                f'{SPACE.names[i]} {"/".join(f"{v:.1f}" for v in weighted_quantiles(GRID_AXES[i], marginals[i]))}'
                for i in range(3)) + f'  (grid {time.perf_counter() - t0:.0f} s)')

    # configurations
    kde_configs = [(10, 1.0)]
    if args.experiment in ('all', 'sensitivity'):
        kde_configs += [(2, 1.0), (5, 1.0), (40, 1.0), (10, 0.5), (10, 0.75), (10, 1.5), (10, 2.0)]
    configs = []
    for name in TOYS:
        for n_eff in (1, 10):
            base = dict(toy=name, n_eff=n_eff, particles=args.particles, marginals=grids[(name, n_eff)])
            if args.experiment in ('all', 'correctness'):
                configs += [dict(base, mode='exact', sims=0, bw=1.0, seed=s) for s in range(args.seeds_exact)]
            configs += [dict(base, mode='kde', sims=S, bw=bw, seed=s) for S, bw in kde_configs
                        for s in range(args.seeds_kde)]
    configs.sort(key=lambda c: -(c['n_eff'] * (c['sims'] + 1)))  # long runs first
    print(f'\n{len(configs)} IBIS runs on {args.workers} workers')

    results, t0 = [], time.perf_counter()
    with multiprocessing.Pool(args.workers) as pool:
        for r in pool.imap_unordered(run_config, configs):
            results.append(r)
            print(f'  [{len(results):3d}/{len(configs)}] {r["toy"]:8s} n_eff {r["n_eff"]:2d} {label(r):32s} seed {r["seed"]}: '
                  f'{r["moves"]:3d} moves, archive ESS {r["archive_ess"]:6.0f}, k_hat {r["khat"]:5.2f}, '
                  f'{r["seconds"]:5.0f} s  ({time.perf_counter() - t0:5.0f} s elapsed)', flush=True)

    # summary
    lines = ['toy,n_eff,config,estimator,runs,w1_course,w1_length,w1_width,bias_course,bias_length,bias_width,'
             'sdratio_course,sdratio_length,sdratio_width,archive_ess,khat,moves,seconds']
    print('\nArchive estimator vs exact posterior (mean over seeds). W1 and bias in posterior SDs; '
          'SD ratio = estimated / exact posterior SD.')
    for name in TOYS:
        for n_eff in (1, 10):
            ref = reference[(name, n_eff)]
            print(f'\n{name}, n_eff = {n_eff}: iid reference ({args.particles} exact draws) W1 = '
                  f'{ref[0]:.3f} / {ref[1]:.3f} / {ref[2]:.3f}')
            print(f'  {"configuration":32s} {"W1 course/length/width":>24s} {"bias":>20s} {"SD ratio":>17s} '
                  f'{"ESS":>6s} {"k_hat":>6s} {"moves":>6s}')
            lines.append(f'{name},{n_eff},iid reference,,20,{ref[0]:.4f},{ref[1]:.4f},{ref[2]:.4f},,,,,,,,,,')
            sel_all = [r for r in results if r['toy'] == name and r['n_eff'] == n_eff]
            for lab in sorted({label(r) for r in sel_all}, key=lambda s: (s != 'exact density', s)):
                sel = [r for r in sel_all if label(r) == lab]
                for est in ('archive', 'particles'):
                    m = {k: np.mean([r[est][k] for r in sel], axis=0) for k in ('w1', 'bias', 'sd_ratio')}
                    a_ess, khat = np.mean([r['archive_ess'] for r in sel]), np.mean([r['khat'] for r in sel])
                    moves, secs = np.mean([r['moves'] for r in sel]), np.mean([r['seconds'] for r in sel])
                    lines.append(f'{name},{n_eff},{lab},{est},{len(sel)},' + ','.join(f'{v:.4f}' for k in
                                 ('w1', 'bias', 'sd_ratio') for v in m[k]) + f',{a_ess:.1f},{khat:.3f},{moves:.1f},{secs:.1f}')
                    if est == 'archive':
                        print(f'  {lab:32s} {" / ".join(f"{v:.3f}" for v in m["w1"]):>24s} '
                              f'{" / ".join(f"{v:+.2f}" for v in m["bias"]):>20s} '
                              f'{" / ".join(f"{v:.2f}" for v in m["sd_ratio"]):>17s} {a_ess:6.0f} {khat:6.2f} {moves:6.0f}')
    with open(os.path.join(args.out, 'toy_ibis_summary.csv'), 'w') as f:
        f.write('\n'.join(lines) + '\n')

    # figures: marginals (seed 0) and sensitivity overview
    for name in TOYS:
        for n_eff in (1, 10):
            fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
            marginals = grids[(name, n_eff)]
            shown = [('exact density', 'archive', 'tab:blue'), ('exact density', 'particles', 'tab:cyan'),
                     ('KDE 10 fields, 1x Silverman', 'archive', 'tab:orange'),
                     ('KDE 10 fields, 2x Silverman', 'archive', 'tab:red')]
            for i in range(3):
                ax, x, p = axs[i], GRID_AXES[i], marginals[i]
                lo, hi = weighted_quantiles(x, p, (0.001, 0.999))
                bins = np.linspace(lo, hi, 40)
                for lab, est, col in shown:
                    r = [r for r in results if r['toy'] == name and r['n_eff'] == n_eff and label(r) == lab
                         and r['seed'] == 0]
                    if r:
                        th, w = r[0][est + '_sample']
                        ax.hist(th[:, i], bins=bins, weights=w, density=True, histtype='step', lw=1.4, color=col,
                                label=f'{lab}: {est}')
                ax.plot(x, p / (x[1] - x[0]), 'k', lw=1.2, label='exact posterior')
                ax.axvline(TRUTH[i], color='0.5', ls='--', lw=1, label='truth')
                ax.set_xlim(lo, hi)
                ax.set_yticks([])
                ax.set_xlabel(SPACE.names[i])
            axs[-1].legend(fontsize=7, loc='upper right')
            fig.suptitle(f'{name} toy, n_eff = {n_eff} (seed 0)')
            fig.tight_layout()
            fig.savefig(os.path.join(args.out, f'toy_{name}_neff{n_eff}_marginals.png'), dpi=130)
            plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(13, 8), sharey='row')
    for c, name in enumerate(TOYS):
        for r_, n_eff in enumerate((1, 10)):
            ax = axs[r_, c]
            sel_all = [r for r in results if r['toy'] == name and r['n_eff'] == n_eff]
            labs = sorted({label(r) for r in sel_all}, key=lambda s: (s != 'exact density', s))
            for j, lab in enumerate(labs):
                vals = [np.mean(r['archive']['w1']) for r in sel_all if label(r) == lab]
                ax.scatter(np.full(len(vals), j), vals, color='tab:orange', s=15)
                ax.plot([j - 0.3, j + 0.3], [np.mean(vals)] * 2, color='k')
            ax.axhline(np.mean(reference[(name, n_eff)]), color='tab:blue', ls='--', lw=1,
                       label=f'{args.particles} iid exact draws')
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=30, ha='right', fontsize=8)
            ax.set_title(f'{name} toy, n_eff = {n_eff}', fontsize=10)
            ax.set_ylabel('W1 to exact posterior [posterior SD]')
            ax.legend(fontsize=8)
    fig.suptitle('Archive estimator: mean Wasserstein-1 distance over the three parameters (dots: seeds)')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'toy_sensitivity.png'), dpi=130)
    plt.close(fig)
    print(f'\nwrote {args.out}/toy_ibis_summary.csv, toy_*_marginals.png, toy_sensitivity.png')


if __name__ == '__main__':
    main()
